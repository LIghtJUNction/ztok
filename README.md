# ztok

<!-- readmeter:views -->
![README](https://github.com/LIghtJUNction/gh-readmeter/releases/download/portfolio-readmeters/repo-1472351531.gif)![README views (estimated)](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.github.com%2Frepos%2FLIghtJUNction%2Fgh-readmeter%2Freleases%2Fassets%2F872163397&query=%24.download_count&label=README%20%E6%9F%A5%E7%9C%8B%E6%AC%A1%E6%95%B0%EF%BC%88%E4%BC%B0%E7%AE%97%EF%BC%89&style=flat-square&labelColor=24292f&color=087f70)
<!-- /readmeter:views -->

用 SmolLM2-135M 和 zstd 无损压缩文件或目录。文本按块建立独立词表，SmolLM2 只给词表中出现的 token 排名。二进制、已压缩格式和高熵文件跳过模型。目录自动打成 tar。

## 安装和使用

在项目根目录使用 uv。

```sh
uv sync
uv run ztok c notes.txt notes.ztok
uv run ztok d notes.ztok restored.txt
```

首次需要推理时，ztok 先找项目的 `models/` 目录和 Hugging Face 缓存，缺少权重时下载 [固定版本的 SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)，权重约 270 MB。可以用 `ZTOK_MODEL_DIR` 指向已有的 SmolLM2 模型目录，或用 `HF_HUB_OFFLINE=1` 离线运行。

```sh
uv run ztok c folder/ folder.tar.ztok
uv run ztok d folder.tar.ztok
tar -xf folder.tar
```

压缩目录时，输出后缀必须包含 `.tar`，例如 `folder.tar.ztok` 或 `folder.tar.zst`。写漏时，ztok 会报错并给出可复制的修正命令。`.tar.ztok` 默认逐个检查 tar 成员，适合的文本文件分别用 SmolLM2 和块内词表编码，再用 zstd 压缩。

`ztok c folder/ folder.tar.zst` 自动走 zstd。它优先复用输出旁已有的 `folder.tar`，其次检查源目录旁的同名 tar。已有 tar 含非文本成员时，ztok 会重新生成过滤后的 tar 数据流。

目录归档默认只纳入 UTF-8 文本文件，排除 `.pyc` 等二进制，并保留目录结构。显式传入单个文件时仍按该文件处理。带目标比例时，完成后会单独报告整个过滤后 tar 的实际压缩比例。

如果输出名以 `.tar` 结尾，`ztok c folder/ folder.tar` 直接生成标准 tar 并退出，跳过 SmolLM2 和 zstd。可以直接用 `tar -xf folder.tar` 解包。

解压默认恢复原文件名。可以用第二个参数指定输出路径，或用 `--dir` 指定恢复目录。支持别名 `c` 和 `d`，已有文件会报冲突。压缩默认优先使用 CUDA。`--device cpu` 或 `--device cuda` 可以显式选择。模型归档要求与编码侧匹配的推理环境。

宽终端左侧滚动显示日志，右上显示当前 token 的排名、rANS 符号和候选概率，右下显示当前文件的累计排名分布和最近的符号序列。第 0 名是模型最看好的候选。排名达到 32 时使用 ESC 符号 32，额外记录排名减 32 的偏移。rANS 将符号合并成字节流。底部显示进度，结束后显示外层 zstd 前的排名流和词表大小。

模型归档使用 SmolLM2 的块词表格式，旧模型生成的归档需要对应版本解压。

## 编码模式

| 模式 | 内层 | 外层 |
|---|---|---|
| 输出 `.zst` / `.zstd` 或指定 `-l 0` | 原始字节 | 标准 zstd |
| 默认（`-l 3`） | SmolLM2-135M + 块词表 + 排名流 | zstd |

第 0 档跳过格式检测、分词、模型下载和推理。建议输出为 `.zst`，可直接交给 `zstd -d`，或用 ztok 解压。原生 zstd 帧只保存文件内容。用其他后缀保存时，解压请指定 `-l 0`。显式指定也是流式解压方式，原始内容即使以 ztok 文件头开头也能按原样恢复。

```sh
uv run ztok c input.txt input.txt.zst
uv run ztok d input.txt.zst restored.txt
```

ztok 从若干候选块长里，按词表开销、估计的排名流大小和推理步数选择。每块记录实际出现过的 token ID，输出层只计算这些 ID 对应的权重行。如果一块有 40 种 token，排名就在 40 个候选中产生。解压读取同一份词表，并用相同的分块、批次形状和顺序计算排名。

CUDA 根据可用显存和预测吞吐选批次，可以用 `--batch-size N` 指定。显存不足时会用较小批次重试。排名流在 rANS 和变长整数之间选择；词表比较逐块存放以及共享词表加块内索引或位图。编码共用一次模型推理，比较原始排名和加入块内已解出词频后的排名。单文件以实际 zstd 归档大小选组合。

`--target-ratio 30%` 报告归档有没有达到原文件大小的 30%。词表也计入归档大小，对于每块几乎每个 token 都不同的文本，词表的开销可能超过排名节省。

文本里的小写 `sha256:` 字段可以折成 32 字节的二进制摘要，SmolLM2 只预测留下的文本。解压时恢复原来的十六进制格式，再校验整个文件的 SHA-256。

```sh
uv run ztok compress input.txt input.ztok
uv run ztok c input.txt tuned.ztok --batch-size 4
uv run ztok decompress input.ztok restored.txt
sha256sum input.txt restored.txt
cmp input.txt restored.txt
```

## 实测

在 RTX 4060 Laptop GPU 上压缩 `4e72541` 的 `README.md`。SmolLM2 选了 2,048 token 的块长和批次 3。ztok 每 32 步批量取回排名，解码时也在 GPU 上保留 token，直接用于下一步推理。压缩约 25 秒，解压约 24 秒，均比优化前的约 27 秒短，恢复后的 SHA-256 一致。

| 模式 | 大小 | 占原文件 |
|---|---:|---:|
| 原文件 | 7,501 B | 100% |
| ztok 输出 `.zst` | 3,959 B | 52.78% |
| ztok + SmolLM2-135M | 2,613 B | 34.84% |
| 旧版 ztok + Qwen3.5-0.8B | 2,285 B | 30.46% |

## 源码压缩复现

```sh
out=$(mktemp -d)
source=src/ztok/__init__.py
zstd -3 -c "$source" > "$out/ztok.zst"
uv run ztok compress "$source" "$out/ztok.ztok"
uv run ztok decompress "$out/ztok.ztok" "$out/ztok.restored"
sha256sum "$source" "$out/ztok.restored"
cmp "$source" "$out/ztok.restored"
wc -c "$source" "$out/ztok.zst" "$out/ztok.ztok"
```
