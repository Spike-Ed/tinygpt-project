# TinyGPT 大作业

用一个小型 GPT 在单机上完成下一 token 预训练、英文短信分类微调和离线权重加载。实测环境为 Apple M1、8 GB 内存、macOS 15.8.1、Python 3.12.15、PyTorch 2.15.0。训练使用 MPS GPU，本地推理用 CPU。

## 文件

- `pretrain.py` 读取自带的《The Verdict》，训练语言模型并逐轮保存模型、AdamW 状态和进度。
- `finetune.py` 从预训练检查点加载 GPT，使用 UCI 短信数据做二分类。脚本同时运行同架构随机初始化对照，按验证集垃圾短信 F1 选择最佳轮次。
- `infer.py` 提供 `generate` 和 `classify` 两种本地推理命令，输出 JSON。
- `runs/verdict-small/` 和 `runs/sms/` 保存报告对应的权重、逐轮结果和演示记录。发行 ZIP 包含权重，本地 Git 跟踪源码和实验记录。
- `test_finetune.py` 验证去重、分层划分、分类指标。公开原始短信由 UCI 提供。

## 准备环境

在 VS Code 打开本目录，打开集成终端。在 Apple 芯片的 Mac 上选择 arm64 的 Python 3.12。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 30 --retries 1 -r requirements.txt
python -B -m unittest -v
```

训练脚本默认检测 MPS，可用 `--device mps` 指定 GPU，或用 `--device cpu` 在 CPU 上运行。分词器第一次使用时会下载词表，之后可使用本地缓存。

## 直接试用随包权重

```bash
python -B infer.py generate --checkpoint runs/verdict-small/checkpoint.pt --text 'Every effort moves you'
python -B infer.py classify --checkpoint runs/sms/classifier.pt --text 'Congratulations! Reply WIN to claim your free shopping voucher today.'
```

分类输出 `ham`（正常短信）或 `spam`（垃圾短信）。`spam_score` 是二分类模型的 softmax 分数。它适合展示分类过程。

## 复现训练

下面的命令把复现实验写入新目录。若目的目录已存在，换一个目录名。

```bash
python -B pretrain.py --epochs 1 --device auto --output runs/repro-lm-first
python -B pretrain.py --epochs 4 --device auto \
  --resume runs/repro-lm-first/checkpoint.pt --output runs/repro-lm
curl --fail --location --connect-timeout 10 --max-time 60 \
  'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip' -o sms.zip
python -B finetune.py --data sms.zip --pretrained runs/repro-lm/checkpoint.pt \
  --epochs 8 --device auto --output runs/repro-sms
```

`--epochs 4` 指总轮数，第二条预训练命令从第 2 轮开始。微调用于评估的测试短信在划分后单独保留。不同设备的软件和浮点计算可能带来指标差异。

## 来源和复用

- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)，参考提交 `5790c0c50bcb7d95bf9ee39f438c09ea31826b7d`。随包保留第 4 章 `gpt.py` 原文件、公开短篇训练文本和 Apache 2.0 许可证。课程项目的新增代码在上列三个入口文件。
- Edith Wharton, [The Verdict](https://www.gutenberg.org/files/306/306-h/306-h.htm#THE_VERDICT)，训练使用上游第 2 章附带的纯文本版本。
- Tiago A. Almeida、José M. Gómez Hidalgo，[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)，UCI，DOI 10.24432/C5CC84。
