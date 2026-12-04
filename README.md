# ztok

用语言模型预测的 token 排名和 zstd 无损压缩单个文件。二进制、已压缩格式和高熵文件跳过模型。目录先用 tar 归档。

## 安装和使用

在项目根目录使用 uv。

```sh
uv sync
uv run ztok compress notes.txt notes.ztok
uv run ztok decompress notes.ztok restored.txt
```

首次需要推理时，ztok 先找项目的 `models/` 目录和 Hugging Face 缓存，再按所选档次下载模型。第一档使用 [Tiny-LLM Q3_K_S GGUF](https://huggingface.co/mradermacher/Tiny-LLM-GGUF/blob/0572b4a71be82815d9d8c6f3901149db680fab79/Tiny-LLM.Q3_K_S.gguf)，约 11 MB。第二、三档使用 [固定版本的 Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，约 1.75 GB。可以用 `ZTOK_MODEL_DIR` 指向已有的所选模型目录，或用 `HF_HUB_OFFLINE=1` 离线运行。

```sh
tar -cf folder.tar folder/
uv run ztok compress folder.tar folder.ztok
uv run ztok decompress folder.ztok restored.tar
tar -xf restored.tar
```

解压默认恢复原文件名。可以用第二个参数指定输出路径，或用 `--dir` 指定恢复目录。支持别名 `c` 和 `d`，已有文件会报冲突。压缩默认优先使用 CUDA。`--device cpu` 或 `--device cuda` 可以显式选择。交互式终端会显示日志、当前 token 的概率分布和底部进度条。模型归档要求与编码侧匹配的推理环境。

## 编码模式

| 档次 | 模型 | 编码 |
|---|---|---|
| `-l 1` | Tiny-LLM | 即时训练 rank-1 LoRA，rANS 排名 |
| `-l 2`（默认） | Qwen3.5-0.8B | 原版全词表排名 |
| `-l 3` | Qwen3.5-0.8B | 即时训练 rank-2 LoRA，rANS 排名 |

LoRA 冻结基础模型，从当前文件训练输出层的稀疏低秩增量。归档保存量化为 int8 的两个因子、缩放值和目标 token ID。解压读取这些参数，对同一个基础模型施加增量。

模型流比直接 zstd 更大时，默认保留后者。加上 `--keep-model` 可以保留模型流，用于对照实验。

第二档的 `--adaptive` 用前缀 token 建立候选集，候选外的 token 用 `ESC` 记录。预测较差的块会跳过后续模型计算。第二档的 `--extreme` 会比较普通排名、rANS 排名，以及带小型上下文适配器的 rANS 排名。

```sh
uv run ztok compress input.txt input.ztok --level 3
uv run ztok decompress input.ztok restored.txt
sha256sum input.txt restored.txt
cmp input.txt restored.txt
```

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

### 三档实测矩阵

输入是旧版 `571a716` 的 `tokz` 源码前 **8,090 B**。三档均在同一台 RTX 4060 Laptop GPU 机器上运行，保留模型流来比较模型差异。归档大小包含文件头、LoRA 参数和 zstd 外层。耗时包含进程启动和模型加载，训练档也含训练时间。纯 zstd 的耗时是同机重复 15 次的中位数，运行在 CPU 上。

| 档次 | 模型和方法 | 归档大小 | LoRA 压前大小 | 压缩耗时 | 解压耗时 |
|---|---|---:|---:|---:|---:|
| 对照 | 纯 `zstd -3` | 3,046 B | 0 B | 1.31 ms | 1.16 ms |
| `-l 1` | Tiny-LLM + rank-1 LoRA | 3,880 B | 123 B | 35.50 s | 32.54 s |
| `-l 2` | Qwen3.5-0.8B | **1,234 B** | 0 B | 59.07 s | 61.37 s |
| `-l 3` | Qwen3.5-0.8B + rank-2 LoRA | 1,524 B | 252 B | 58.85 s | 60.10 s |

四组解压结果均与原文件逐字节一致。第二档在这个样本上体积最小。第三档的训练损失从 1.771 降到 1.707 nats/token，最终归档比第二档多 290 B。第一档是三种模型方案里用时最短的一档。

### 旧版 Qwen 对照

旧版 `571a716` 用 **24,257 B** 的 `tokz` 源码作输入，Qwen 分词得到 5,978 个 token。直接用 `zstd -3` 得到 **8,001 B**，Qwen 排名加 zstd 得到 **3,129 B**，解压后的 SHA-256 与原文一致。

当时的文件列表。

```text
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz
.rw-r--r--  3.1k lightjunction  4 12月  21:05 tokz.tokz
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz.tokz.decompress
.rw-r--r--  8.0k lightjunction  4 12月  21:13 tokz.zst
```
