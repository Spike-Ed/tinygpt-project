# TinyGPT 大作业

用一个小型 GPT 在单机上完成下一 token 预训练、英文短信分类微调和离线权重加载。实测环境为 Apple M1、8 GB 内存、macOS 15.8.1、Python 3.12.15、PyTorch 2.15.0。训练使用 MPS GPU，本地推理用 CPU。

## 文件

- `pretrain.py` 读取自带的《The Verdict》，训练语言模型并逐轮保存模型、AdamW 状态和进度。
- `finetune.py` 从预训练检查点加载 GPT，使用 UCI 短信数据做二分类。脚本同时运行同架构随机初始化对照，按验证集垃圾短信 F1 选择最佳轮次。
- `infer.py` 提供 `generate` 和 `classify` 两种本地推理命令，输出 JSON。
- Git 仓库跟踪源码、运行说明和实验记录。`runs/verdict-small/` 与 `runs/sms/` 中的 JSON 是原始实验指标和演示记录。复现训练会在本地生成新的 `.pt` 权重。
- `test_finetune.py` 验证去重、分层划分、分类指标。公开原始短信由 UCI 提供。

## 1. 准备环境

从 GitHub 克隆后，在 VS Code 打开 `tinygpt-project` 文件夹。确认集成终端当前位于仓库根目录（可以看到 `pretrain.py` 和 `requirements.txt`），以下命令都在同一个终端执行。在 Apple 芯片的 Mac 上使用 arm64 的 Python 3.12。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 30 --retries 1 -r requirements.txt
python -B -m unittest -v
```

训练脚本默认检测 MPS，可用 `--device mps` 指定 GPU，或用 `--device cpu` 在 CPU 上运行。分词器第一次使用时会下载词表，之后可使用本地缓存。

## 2. 复现训练

第一次运行请按顺序执行下面的命令。重跑时使用新的输出目录，并同步更新后续命令中的 `--resume`、`--pretrained` 和 `--checkpoint` 路径。

```bash
python -B pretrain.py --epochs 1 --device auto --output runs/repro-lm-first
python -B pretrain.py --epochs 4 --device auto \
  --resume runs/repro-lm-first/checkpoint.pt --output runs/repro-lm
curl --fail --location --connect-timeout 10 --max-time 60 \
  'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip' -o sms.zip
python -B finetune.py --data sms.zip --pretrained runs/repro-lm/checkpoint.pt \
  --epochs 8 --device auto --output runs/repro-sms
```

`--epochs 4` 是预训练的总轮数，第二条命令从第 1 轮的检查点恢复，继续完成第 2 到第 4 轮。最后一条用续训完成后的权重做短信分类微调，并在独立测试集上评估。

## 3. 用本次训练生成的权重推理

```bash
python -B infer.py generate --checkpoint runs/repro-lm/checkpoint.pt \
  --text 'Every effort moves you'
python -B infer.py classify --checkpoint runs/repro-sms/classifier.pt \
  --text 'Congratulations! Reply WIN to claim your free shopping voucher today.'
```

### 怎样确认复现成功

- 单元测试输出 `Ran 3 tests` 和 `OK`。
- 预训练输出 `runs/repro-lm/checkpoint.pt`，短信微调输出 `runs/repro-sms/classifier.pt`。各自目录中都有 `metrics.json`。
- 两条推理命令都应输出 JSON。续写输出 `generated_text`；短信分类输出 `label`（`ham` 为正常短信，`spam` 为垃圾短信）和 `spam_score`（垃圾类的 softmax 分数）。

原实验把示例购物券短信判为 `spam`，固定提示的续写则可能连续生成逗号。不同设备的软件版本和浮点计算可能带来预测或指标差异。

## 已有本地交付 ZIP 时

如果已经拿到 `TinyGPT源码与实验_v1.0_20261203.zip`，解压后在 VS Code 打开其中的 `tinygpt-project`，完成第 1 步。可以直接执行第 3 步，把续写命令的 `--checkpoint` 改成 `runs/verdict-small/checkpoint.pt`，把分类命令的 `--checkpoint` 改成 `runs/sms/classifier.pt`。

## 来源和复用

- Sebastian Raschka, [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)，参考提交 `5790c0c50bcb7d95bf9ee39f438c09ea31826b7d`。随包保留第 4 章 `gpt.py` 原文件、公开短篇训练文本和 Apache 2.0 许可证。课程项目的新增代码在上列三个入口文件。
- Edith Wharton, [The Verdict](https://www.gutenberg.org/files/306/306-h/306-h.htm#THE_VERDICT)，训练使用上游第 2 章附带的纯文本版本。
- Tiago A. Almeida、José M. Gómez Hidalgo，[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)，UCI，DOI 10.24432/C5CC84。
