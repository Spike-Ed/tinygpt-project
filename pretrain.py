"""在本机用 The Verdict 预训练一个小型 GPT。

模型、分词窗口和生成函数来自 Sebastian Raschka 的 LLMs-from-scratch
第 4 章。训练流程参考第 5 章。参考仓库保留其 Apache 2.0 许可证。
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "LLMs-from-scratch"
CORPUS = Path("LLMs-from-scratch/ch02/01_main-chapter-code/the-verdict.txt")
sys.path.insert(0, str(SOURCE / "ch04/01_main-chapter-code"))
from gpt import GPTDatasetV1, GPTModel, generate_text_simple

PROMPT = "Every effort moves you"
SETTINGS = {"seed": 123, "batch_size": 4, "learning_rate": 0.001, "train_ratio": 0.9}
CONFIG = {
    "vocab_size": 50257,
    "context_length": 32,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


def batch_loss(model, batch, device):
    inputs, targets = (tensor.to(device) for tensor in batch)
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = sum(
        batch_loss(model, batch, device).item() * len(batch[0])
        for batch in loader
    )
    mean_loss = total / len(loader.dataset)
    if not math.isfinite(mean_loss):
        raise RuntimeError("评估损失出现非有限数值，保留上一次已保存的检查点。")
    return mean_loss


@torch.no_grad()
def sample_text(model, tokenizer, device):
    model.eval()
    prompt = torch.tensor([tokenizer.encode(PROMPT)], device=device)
    ids = generate_text_simple(
        model, prompt, max_new_tokens=16, context_size=CONFIG["context_length"]
    )
    return tokenizer.decode(ids[0].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4, help="总轮数，包含已经训练的轮数")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, required=True, help="新的输出目录")
    parser.add_argument("--resume", type=Path, help="要继续训练的 checkpoint.pt")
    args = parser.parse_args()

    mps_available = torch.backends.mps.is_available()
    device_name = args.device
    if device_name == "auto":
        device_name = "mps" if mps_available else "cpu"
    if device_name == "mps" and not mps_available:
        parser.error("当前进程无法使用 MPS。可在 Mac 终端运行，或选择 --device cpu。")
    device = torch.device(device_name)

    raw = (ROOT / CORPUS).read_bytes()
    corpus_hash = hashlib.sha256(raw).hexdigest()
    saved = None
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (saved["config"], saved["settings"], saved["corpus_sha256"]) != (
            CONFIG, SETTINGS, corpus_hash
        ):
            parser.error("检查点的模型、训练设置或语料与当前脚本不一致。")
    finished_epochs = saved["epoch"] if saved else 0
    if args.epochs <= finished_epochs:
        parser.error(f"--epochs 必须大于已完成轮数 {finished_epochs}。")
    if args.output.exists():
        parser.error(f"输出目录已存在，请指定新目录：{args.output}")

    # 先切开原文，再分别分词，防止输入窗口跨越训练和验证边界。
    text = raw.decode("utf-8")
    split = int(SETTINGS["train_ratio"] * len(text))
    tokenizer = tiktoken.get_encoding("gpt2")
    context = CONFIG["context_length"]
    training = GPTDatasetV1(text[:split], tokenizer, context, context)
    validation = GPTDatasetV1(text[split:], tokenizer, context, context)
    loaders = {"train": training, "val": validation}
    eval_loaders = {
        name: DataLoader(data, batch_size=SETTINGS["batch_size"], shuffle=False)
        for name, data in loaders.items()
    }

    torch.manual_seed(SETTINGS["seed"])
    model = GPTModel(CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"])
    param_count = sum(param.numel() for param in model.parameters())
    print(
        f"设备 {device} | 参数量 {param_count:,} | "
        f"训练窗口 {len(training)} | 验证窗口 {len(validation)}",
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    step = 0
    history = []
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        step = saved["step"]
        sample_before = saved["sample_before"]
        print(f"已恢复第 {finished_epochs} 轮、第 {step} 步", flush=True)
        del saved
    else:
        sample_before = sample_text(model, tokenizer, device)

    for epoch in range(finished_epochs + 1, args.epochs + 1):
        if not history:
            history.append({
                "epoch": 0,
                "step": 0,
                "train_loss": evaluate(model, eval_loaders["train"], device),
                "val_loss": evaluate(model, eval_loaders["val"], device),
            })
            print(
                f"训练前 | 训练损失 {history[0]['train_loss']:.4f} | "
                f"验证损失 {history[0]['val_loss']:.4f}",
                flush=True,
            )

        started = time.monotonic()
        # 每轮用固定种子打乱窗口，重新启动后可从下一轮接着打乱。
        shuffle = torch.Generator().manual_seed(SETTINGS["seed"] + epoch)
        train_loader = DataLoader(
            training, batch_size=SETTINGS["batch_size"], shuffle=True, generator=shuffle
        )
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, device)
            loss.backward()
            optimizer.step()
            step += 1

        training_loss = evaluate(model, eval_loaders["train"], device)
        validation_loss = evaluate(model, eval_loaders["val"], device)
        seconds = time.monotonic() - started
        history.append({
            "epoch": epoch,
            "step": step,
            "train_loss": training_loss,
            "val_loss": validation_loss,
            "seconds": round(seconds, 3),
        })

        # 先写临时文件，完整写入后再替换上一轮的检查点。
        checkpoint_temp = args.output / "checkpoint.tmp"
        try:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": CONFIG,
                "settings": SETTINGS,
                "corpus_sha256": corpus_hash,
                "epoch": epoch,
                "step": step,
                "history": history,
                "sample_before": sample_before,
            }, checkpoint_temp)
            checkpoint_temp.replace(args.output / "checkpoint.pt")
        finally:
            checkpoint_temp.unlink(missing_ok=True)

        print(
            f"第 {epoch} 轮 | 第 {step} 步 | 训练损失 {training_loss:.4f} "
            f"| 验证损失 {validation_loss:.4f} | {seconds:.1f} 秒",
            flush=True,
        )

    metrics = {
        "device": device_name,
        "parameters": param_count,
        "corpus": str(CORPUS),
        "corpus_sha256": corpus_hash,
        "tokenizer": tokenizer.name,
        "train_windows": len(training),
        "val_windows": len(validation),
        "config": CONFIG,
        "settings": SETTINGS,
        "history": history,
        "prompt": PROMPT,
        "sample_before": sample_before,
        "sample_after": sample_text(model, tokenizer, device),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"训练前续写 {metrics['sample_before']!r}", flush=True)
    print(f"训练后续写 {metrics['sample_after']!r}", flush=True)


if __name__ == "__main__":
    main()
