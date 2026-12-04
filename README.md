# ztok

用 Qwen3.5-0.8B 的 token 预测排名和 zstd 无损压缩单个文件。二进制、已压缩格式和高熵文件跳过模型。目录先用 tar 归档。

## 安装和使用

在项目根目录使用 uv。

```sh
uv sync
uv run ztok compress notes.txt notes.ztok
uv run ztok decompress notes.ztok restored.txt
```

首次需要推理时，ztok 先找项目里的 `models/Qwen3.5-0.8B/` 和 Hugging Face 缓存。缺权重时自动下载 [固定版本的 Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，约 1.75 GB。可以通过 `ZTOK_MODEL_DIR` 指向已有的同版本模型目录，或用 `HF_HUB_OFFLINE=1` 离线运行。

```sh
tar -cf folder.tar folder/
uv run ztok compress folder.tar folder.ztok
uv run ztok decompress folder.ztok restored.tar
tar -xf restored.tar
```

解压默认恢复原文件名。可以用第二个参数指定输出路径，或用 `--dir` 指定恢复目录。支持别名 `c` 和 `d`，已有文件会报冲突。压缩默认优先使用 CUDA。`--device cpu` 或 `--device cuda` 可以显式选择。交互式终端会显示日志、当前 token 的概率分布和底部进度条。模型归档要求与编码侧匹配的推理环境。

## 编码模式

- 默认按旧版 Qwen 的全词表预测排名编码。归档会在原字节和模型排名之间选择经 zstd 后较小的一种。
- `--adaptive` 用前缀中的 token 建立候选集，候选外的 token 用 `ESC` 记录。预测较差的块会跳过后续模型计算。
- `--extreme` 基于当前文件训练一个最多 256 B 的稀疏上下文适配器。它对反复出现的两个 token 上下文学习一个输出偏置，再用 rANS 编码排名。压缩端实际比较普通排名、无适配器的 rANS、带适配器的 rANS 和原字节四种结果，把适配器的体积算在内。解压读取归档里的适配器，对同一基础模型的输出排名应用相同偏置。

```sh
uv run ztok compress input.txt input.ztok --extreme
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

### 旧版 Qwen 对照

旧版 `571a716` 用 **24,257 B** 的 `tokz` 源码作输入，Qwen 分词得到 5,978 个 token。直接用 `zstd -3` 得到 **8,001 B**，Qwen 排名加 zstd 得到 **3,129 B**，解压后的 SHA-256 与原文一致。

当时的文件列表。

```text
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz
.rw-r--r--  3.1k lightjunction  4 12月  21:05 tokz.tokz
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz.tokz.decompress
.rw-r--r--  8.0k lightjunction  4 12月  21:13 tokz.zst
```
