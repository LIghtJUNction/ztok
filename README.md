# ztok

用 Qwen3.5-0.8B 和 zstd 无损压缩文件或目录。默认启用即时 LoRA，二进制、已压缩格式和高熵文件跳过模型。目录自动打成 tar。

## 安装和使用

在项目根目录使用 uv。

```sh
uv sync
uv run ztok c notes.txt notes.ztok
uv run ztok d notes.ztok restored.txt
```

首次需要推理时，ztok 先找项目的 `models/` 目录和 Hugging Face 缓存，缺少权重时下载 [固定版本的 Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，约 1.75 GB。可以用 `ZTOK_MODEL_DIR` 指向已有的 Qwen 模型目录，或用 `HF_HUB_OFFLINE=1` 离线运行。

```sh
uv run ztok c folder/ folder.tar.ztok
uv run ztok d folder.tar.ztok
tar -xf folder.tar
```

压缩目录时，输出后缀必须包含 `.tar`，例如 `folder.tar.ztok` 或 `folder.tar.zst`。写漏时，ztok 会报错并给出可复制的修正命令。`.tar.ztok` 默认逐个检查 tar 成员，适合的文本文件分别用 Qwen 和即时 LoRA 编码，再用 zstd 压缩。

`ztok c folder/ folder.tar.zst` 自动走 zstd。它优先复用输出旁已有的 `folder.tar`，其次检查源目录旁的同名 tar。已有 tar 含非文本成员时，ztok 会重新生成过滤后的 tar 数据流。

目录归档默认只纳入 UTF-8 文本文件，排除 `.pyc` 等二进制，并保留目录结构。显式传入单个文件时仍按该文件处理。带目标比例时，完成后会单独报告整个过滤后 tar 的实际压缩比例。

如果输出名以 `.tar` 结尾，`ztok c folder/ folder.tar` 直接生成标准 tar 并退出，跳过 Qwen 和 zstd。可以直接用 `tar -xf folder.tar` 解包。

解压默认恢复原文件名。可以用第二个参数指定输出路径，或用 `--dir` 指定恢复目录。支持别名 `c` 和 `d`，已有文件会报冲突。压缩默认优先使用 CUDA。`--device cpu` 或 `--device cuda` 可以显式选择。模型归档要求与编码侧匹配的推理环境。

宽终端左侧滚动显示日志，右上显示当前 token 的排名、rANS 符号和候选概率，右下显示当前文件的累计排名分布和最近的符号序列。第 0 名是模型最看好的候选。排名达到 32 时使用 ESC 符号 32，额外记录排名减 32 的偏移。rANS 将符号合并成字节流。底部显示进度，结束后显示外层 zstd 前的排名流和 LoRA 大小。

解压 0.1.0 生成的 Tiny-LLM（旧第 1 档）和普通 Qwen（旧第 2 档）模型归档时，使用 `ztok==0.1.0`。

## 编码模式

| 模式 | 内层 | 外层 |
|---|---|---|
| 输出 `.zst` / `.zstd` 或指定 `-l 0` | 原始字节 | 标准 zstd |
| 默认（`-l 3`） | Qwen3.5-0.8B + 即时 rank-2 LoRA + rANS 排名 | zstd |

第 0 档跳过格式检测、分词、模型下载和推理。建议输出为 `.zst`，可直接交给 `zstd -d`，或用 ztok 解压。原生 zstd 帧只保存文件内容。用其他后缀保存时，解压请指定 `-l 0`。显式指定也是流式解压方式，原始内容即使以 ztok 文件头开头也能按原样恢复。

```sh
uv run ztok c input.txt input.txt.zst
uv run ztok d input.txt.zst restored.txt
```

ztok 在第一遍编码时缓存冻结模型的隐藏状态。每轮 LoRA 训练按当前排名挑选异常点和已排第 0 的样本，再复用缓存重算输出层排名。默认训练两轮，每轮最多 128 步。每 8 步和达到上限时检查量化后的排名；连续多次检查都没有改善时，本轮会提前停止。

`--lora-rounds N` 调整训练轮数，`--lora-steps N` 调整每轮的步数上限。例如 `ztok c input.txt input.ztok --lora-rounds 4 --lora-steps 64`。设 `--lora-rounds 0` 即可用基础模型编码。小于 1 KiB 的文本跳过 LoRA 训练，基础模型仍优先使用可用的 CUDA。归档只保存最终采用的一份适配器。大文件的隐藏状态缓存会自动使用系统临时目录，并在编码结束后清理。

`--target-ratio 30%` 表示归档目标为原文件大小的 30%，并把 LoRA 在进入 zstd 前的大小限制在同一预算内。ztok 在预算内逐级增加容量，在达标的候选中优先保留零排名最多的一份。排名全为 0 时只保存 token 数，排名流占 0 字节。没有候选达标时，保留实测最小的归档。

目标面板显示试验、最优曲线和各候选的第 0 名数量。`Saved` 是只比较排名时估计省下的字节，`LoRA` 是量化权重在外层 zstd 前的大小。连续两级没有取得进展时停止扩大。基础候选生成后，按 Ctrl+C 会写出当前最佳的可解压归档。目录归档的目标按单个成员的 zstd 大小估计。

文本成功完成 Qwen 编码后，ztok 保留 LoRA 和排名流，归档大小可能超过原文件。

长文本按 512 个 token 固定分块。每块从同一前缀开始，整份文件共用一份 LoRA。CUDA 先用当前可用显存估算批次上限，再给大文件试速，按预计总耗时选择批次。可以用 `--batch-size N` 直接指定，显存不足时会缩小批次重试。自动设备模式在显存连模型或单个块都放不下时改用 CPU。归档记录实际使用的批次，解压按同样的批次形状和顺序运行。日志会报告批次、第 0 名占比和 ESC 数量。

排名流会比较 rANS 和变长整数两种表示，以及基础模型和训练后 LoRA 的排名。单文件选外层 zstd 压缩后更小的组合，tar 成员以各自的 zstd 大小估计。新版使用紧凑二进制归档头，旧版固定切块和动态切块归档仍可解压。

文本里的小写 `sha256:` 字段可以折成 32 字节的二进制摘要，Qwen 只预测留下的文本。解压时恢复原来的十六进制格式，再校验整个文件的 SHA-256。

```sh
uv run ztok compress input.txt input.ztok
uv run ztok c input.txt tuned.ztok --batch-size 4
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

### 实测对比

输入是旧版 `571a716` 的 `tokz` 源码前 **8,090 B**。Qwen + LoRA 在 RTX 4060 Laptop GPU 上运行。归档大小包含文件头、LoRA 参数和 zstd 外层，耗时包含进程启动、模型加载和训练。纯 zstd 的耗时是同机 CPU 上重复 15 次的中位数。两组解压结果均与原文件逐字节一致。

| 档次 | 模型和方法 | 归档大小 | LoRA 压前大小 | 压缩耗时 | 解压耗时 |
|---|---|---:|---:|---:|---:|
| 对照 | 纯 `zstd -3`，第 0 档使用相同算法 | 3,046 B | 0 B | 1.31 ms | 1.16 ms |
| `-l 3` | Qwen3.5-0.8B + rank-2 LoRA | 1,524 B | 252 B | 58.85 s | 60.10 s |

### 旧版 Qwen 对照

旧版 `571a716` 用 **24,257 B** 的 `tokz` 源码作输入，Qwen 分词得到 5,978 个 token。直接用 `zstd -3` 得到 **8,001 B**，Qwen 排名加 zstd 得到 **3,129 B**，解压后的 SHA-256 与原文一致。

当时的文件列表。

```text
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz
.rw-r--r--  3.1k lightjunction  4 12月  21:05 tokz.tokz
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz.tokz.decompress
.rw-r--r--  8.0k lightjunction  4 12月  21:13 tokz.zst
```
