# tokz

用 Qwen3.5-0.8B 和 zstd 无损压缩文件或文件夹的 Python 原型。模型权重和分词器在 `models/Qwen3.5-0.8B/`，运行时离线加载。本地权重对应 [Qwen/Qwen3.5-0.8B 的固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。

## 安装和使用

克隆仓库后安装依赖，再下载指定版本的模型。权重约 1.75 GB。

```sh
uv venv
uv pip install --torch-backend=auto -r requirements.txt
source .venv/bin/activate

hf download Qwen/Qwen3.5-0.8B \
  LICENSE config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
  model.safetensors.index.json model.safetensors-00001-of-00001.safetensors \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --local-dir models/Qwen3.5-0.8B

./tokz compress input.txt notes.tokz
./tokz compress my-folder backup.tokz
./tokz decompress backup.tokz --dir restored
./tokz decompress notes.tokz restored-note.txt
```

`compress`（`c`）的最后一个参数是输出文件名。`decompress`（`d`）默认在当前目录恢复原名，也可以用 `-d` / `--dir` 选择目录，或用第二个位置参数指定恢复路径。现有文件和目录会报冲突。文件夹会保留目录结构、空目录和指向目录内部的链接。

内层对可以无损分词且适合模型上下文的 UTF-8 文件逐 token 写入模型预测排名。二进制文件和无法走模型编码的文件按原始字节存入内层。外层用标准 zstd 压缩整个归档。压缩单个文本文件时，可以用 `--prefix` 指定和文件开头完全匹配的文本，省略时从模型的 EOS token 开始。

单个 UTF-8 文件也可以分开运行两层。

```sh
./tokz encode input.txt input.qrank
zstd -3 input.qrank
zstd -dc input.qrank.zst > decoded.qrank
./tokz decode decoded.qrank restored.txt
```

原型在内存中处理归档。压缩默认优先用 CUDA GPU，PyTorch 没有可用的 CUDA 时用 CPU。可以用 `--device cpu` 指定 CPU，或用 `--device cuda` 要求 CUDA。模型使用 FP32 推理，解压会按归档里的设备和依赖版本还原。早期归档使用 CPU。

交互式终端会在顶部滚动显示日志，中间显示当前 token 的预测概率、实际 token 和从零开始的排名，底部显示进度、速度和预计剩余时间。重定向日志时改用逐行进度。可以用 Ctrl+C 中断。短文本可能因文件头而变大。

## 原型实测

用 `571a716` 版本的 `tokz` 源码作为输入，共 24,257 B、5,978 个 token。模型排名流占 6,131 B。加上归档结构并用 zstd 压缩后，归档为 **3,129 B**。同一源码直接用 `zstd -3` 压缩是 **8,001 B**。解压后的文件与原文 SHA-256 一致。这是一份 Python 源码的结果，其他输入的压缩率会不同。

```sh
out=$(mktemp -d)

# 两种方法都压缩项目根目录下的 Python 源文件 tokz
zstd -3 -c tokz > "$out/tokz.zst"
./tokz compress tokz "$out/tokz.tokz" --device cuda

# 解压 tokz 归档并验证原文件和恢复文件一致
./tokz decompress "$out/tokz.tokz" "$out/tokz.restored"
sha256sum tokz "$out/tokz.restored"
cmp tokz "$out/tokz.restored"

wc -c tokz "$out/tokz.zst" "$out/tokz.tokz"
```

实测时的文件列表。

```text
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz
.rw-r--r--  3.1k lightjunction  4 12月  21:05 tokz.tokz
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz.tokz.decompress
.rw-r--r--  8.0k lightjunction  4 12月  21:13 tokz.zst
```

另一个 158-token 样本在 RTX 4060 Laptop GPU 上实测压缩约 30 tok/s、解压约 36 tok/s，计入首次推理，排除模型加载。接下来先测清每个 token 的推理与排名开销，再提高吞吐量，同时用逐字节往返和纯 zstd 对照检查每次改动。
