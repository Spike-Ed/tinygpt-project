"""加载已保存的小型 GPT，在本机续写英文文本或判断英文短信类别。"""

import argparse
import json
from pathlib import Path

import tiktoken
import torch

from finetune import build_classifier, encode_sms, sms_logits
from pretrain import GPTModel, generate_text_simple


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="task", required=True)
    generate = subcommands.add_parser("generate", help="加载预训练模型续写")
    classify = subcommands.add_parser("classify", help="加载微调模型分类")
    for command in (generate, classify):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--text", required=True)
    generate.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()

    if not args.text.strip() or (args.task == "generate" and args.tokens < 1):
        parser.error("请输入非空文本，并将生成长度设置为正数。")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    context = config["context_length"]
    tokenizer = tiktoken.get_encoding("gpt2")
    if args.task == "generate":
        model = GPTModel(config)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        prompt = torch.tensor([tokenizer.encode_ordinary(args.text)])
        ids = generate_text_simple(model, prompt, max_new_tokens=args.tokens, context_size=context)
        print(json.dumps({"generated_text": tokenizer.decode(ids[0].tolist())}))
        return

    model = build_classifier(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokens, last = encode_sms(args.text, tokenizer, context)
    scores = sms_logits(model, tokens.unsqueeze(0), torch.tensor([last]))[0].softmax(dim=0)
    labels = checkpoint["labels"]
    result = {
        "label": max(labels, key=lambda name: scores[labels[name]].item()),
        "spam_score": round(scores[labels["spam"]].item(), 4),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
