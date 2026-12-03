"""从本项目的 GPT 检查点微调英文短信分类器，并运行随机初始化对照。"""

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import tiktoken
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pretrain import GPTModel

LABELS = {"ham": 0, "spam": 1}


def load_sms(path):
    """读取 UCI 官方 ZIP，按折叠大小写和空白后的正文去重。"""
    with ZipFile(path) as archive:
        raw = archive.read("SMSSpamCollection").decode("utf-8-sig")
    groups = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        label, text = line.split("\t", maxsplit=1)
        key = " ".join(text.casefold().split())
        if label not in LABELS or not key:
            raise ValueError("数据集包含无效的标签或空短信")
        groups.setdefault(key, []).append((text.strip(), LABELS[label]))

    rows = []
    counts = {"raw_rows": 0, "duplicates_removed": 0, "conflicting_rows_removed": 0}
    for group in groups.values():
        counts["raw_rows"] += len(group)
        if len({label for _, label in group}) > 1:
            counts["conflicting_rows_removed"] += len(group)
            continue
        rows.append(group[0])
        counts["duplicates_removed"] += len(group) - 1
    return rows, counts


def split_sms(rows, seed):
    """各类别独立打乱并分成约 80% / 10% / 10%。"""
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for label in LABELS.values():
        group = [row for row in rows if row[1] == label]
        rng.shuffle(group)
        end_train = len(group) * 8 // 10
        end_val = len(group) * 9 // 10
        chunks = (group[:end_train], group[end_train:end_val], group[end_val:])
        if any(not chunk for chunk in chunks):
            raise ValueError("每个划分都需要包含正常短信与垃圾短信")
        for name, items in zip(splits, chunks):
            splits[name].extend(items)
    return splits


def encode_sms(text, tokenizer, context):
    tokens = tokenizer.encode_ordinary(text.strip())[:context]
    if not tokens:
        raise ValueError("请输入非空短信")
    last_position = len(tokens) - 1
    tokens.extend([tokenizer.eot_token] * (context - len(tokens)))
    return torch.tensor(tokens), last_position


class SmsDataset(Dataset):
    def __init__(self, rows, tokenizer, context):
        self.items = [
            (*encode_sms(text, tokenizer, context), label)
            for text, label in rows
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def build_classifier(config, pretrained_weights=None):
    model = GPTModel(config)
    if pretrained_weights is not None:
        model.load_state_dict(pretrained_weights)
    model.out_head = nn.Linear(config["emb_dim"], len(LABELS))
    return model


def sms_logits(model, tokens, last_positions):
    # 因果注意力下，右侧填充不会影响最后一个有效 token。
    rows = torch.arange(tokens.size(0), device=tokens.device)
    return model(tokens)[rows, last_positions]


def binary_metrics(predictions, targets):
    tp = int(((predictions == 1) & (targets == 1)).sum())
    fp = int(((predictions == 1) & (targets == 0)).sum())
    tn = int(((predictions == 0) & (targets == 0)).sum())
    fn = int(((predictions == 0) & (targets == 1)).sum())
    return {
        "accuracy": (tp + tn) / len(targets),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    for tokens, last, labels in loader:
        scores = sms_logits(model, tokens.to(device), last.to(device))
        predictions.append(scores.argmax(dim=1).cpu())
        targets.append(labels)
    return binary_metrics(torch.cat(predictions), torch.cat(targets))


def run_training(model, datasets, class_weights, settings, device, name):
    train_loader = DataLoader(
        datasets["train"], batch_size=settings["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(settings["seed"]),
    )
    evaluation = {
        name: DataLoader(datasets[name], batch_size=settings["batch_size"])
        for name in ("val", "test")
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    best_f1, best_epoch, best_weights = -1.0, 0, None
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        started = time.monotonic()
        model.train()
        loss_numerator, weight_sum = 0.0, 0.0
        for tokens, last, labels in train_loader:
            tokens, last, labels = tokens.to(device), last.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = sms_logits(model, tokens, last)
            batch_loss = F.cross_entropy(scores, labels, weight=class_weights, reduction="sum")
            batch_weight = class_weights[labels].sum()
            loss = batch_loss / batch_weight
            loss.backward()
            optimizer.step()
            loss_numerator += batch_loss.item()
            weight_sum += batch_weight.item()

        average = loss_numerator / weight_sum
        if not math.isfinite(average):
            raise RuntimeError(f"{name} 第 {epoch} 轮出现非有限损失")
        validation = evaluate(model, evaluation["val"], device)
        if validation["f1"] > best_f1:
            best_f1, best_epoch = validation["f1"], epoch
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append({
            "epoch": epoch, "train_loss": average, "validation": validation,
            "seconds": round(time.monotonic() - started, 3),
        })
        print(f"{name} {epoch:02d} | loss={average:.4f} | val F1={validation['f1']:.4f}", flush=True)

    model.load_state_dict(best_weights)
    test = evaluate(model, evaluation["test"], device)
    print(f"{name} | best epoch={best_epoch} | test F1={test['f1']:.4f}", flush=True)
    return {"history": history, "best_epoch": best_epoch, "test": test}, best_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="UCI 原始 ZIP")
    parser.add_argument("--pretrained", type=Path, required=True, help="本项目的预训练检查点")
    parser.add_argument("--output", type=Path, required=True, help="新的输出目录")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    if args.epochs < 1 or args.output.exists():
        parser.error("轮数至少为 1，且输出目录必须是新目录。")
    mps = torch.backends.mps.is_available()
    if args.device == "mps" and not mps:
        parser.error("当前进程无法使用 MPS。")
    device = torch.device(("mps" if mps else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    settings = {"epochs": args.epochs, "seed": 123, "batch_size": 32, "learning_rate": 0.001}
    checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    rows, counts = load_sms(args.data)
    splits = split_sms(rows, settings["seed"])
    class_counts = {
        name: dict(Counter(label for _, label in values))
        for name, values in splits.items()
    }
    print(f"device={device} | rows={counts} | splits={class_counts}", flush=True)
    tokenizer = tiktoken.get_encoding("gpt2")
    datasets = {
        name: SmsDataset(values, tokenizer, config["context_length"])
        for name, values in splits.items()
    }
    train_counts = class_counts["train"]
    class_weights = torch.tensor(
        [len(splits["train"]) / (2 * train_counts[label]) for label in LABELS.values()],
        device=device,
    )
    test_labels = torch.tensor([label for _, label in splits["test"]])
    majority = binary_metrics(torch.zeros_like(test_labels), test_labels)
    for name, weights in (("pretrained", checkpoint["model"]), ("random_init", None)):
        torch.manual_seed(settings["seed"])
        model = build_classifier(config, weights).to(device)
        results, best_weights = run_training(model, datasets, class_weights, settings, device, name)
        if name == "pretrained":
            pretrained_results, classifier_weights = results, best_weights
        else:
            random_results = results

    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({"model": classifier_weights, "config": config, "labels": LABELS},
               args.output / "classifier.pt")
    metrics = {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "counts": counts,
        "splits": {name: {kind: by_label[label] for kind, label in LABELS.items()}
                   for name, by_label in class_counts.items()},
        "pretraining_step": checkpoint["step"],
        "settings": settings,
        "config": config,
        "class_weights": class_weights.tolist(),
        "majority": majority,
        "pretrained": pretrained_results,
        "random_init": random_results,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
