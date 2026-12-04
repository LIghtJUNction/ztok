# tokz

用 Tiny-LLM 和 zstd 无损压缩文件或文件夹的 Python 原型。默认模型是 [Tiny-LLM Q3_K_S GGUF](https://huggingface.co/mradermacher/Tiny-LLM-GGUF/blob/0572b4a71be82815d9d8c6f3901149db680fab79/Tiny-LLM.Q3_K_S.gguf)。这个版本和 Q2_K 一样大，并列该仓库最小，单个 **11,079,680 B** 的 GGUF 同时包含权重和分词器。运行时离线加载。

## 安装和使用

克隆仓库后安装依赖，再下载指定版本的模型。

```sh
uv venv
uv pip install --torch-backend=auto -r requirements.txt
source .venv/bin/activate

hf download mradermacher/Tiny-LLM-GGUF Tiny-LLM.Q3_K_S.gguf \
  --revision 0572b4a71be82815d9d8c6f3901149db680fab79 \
  --local-dir models/Tiny-LLM

./tokz compress input.txt notes.tokz
./tokz compress my-folder backup.tokz
./tokz decompress backup.tokz --dir restored
./tokz decompress notes.tokz restored-note.txt
```

`compress`（`c`）的最后一个参数是输出文件名。`decompress`（`d`）默认在当前目录恢复原名，也可以用 `-d` / `--dir` 选择目录，或用第二个位置参数指定恢复路径。现有文件和目录会报冲突。文件夹会保留目录结构、空目录和指向目录内部的链接。

内层对可无损分词的 UTF-8 使用自适应候选。解压端用共享常用 token 和每 16 个位置之前已恢复的 token 重建候选集，归档无需保存文件词表。命中时只计算候选 logits 并按位写排名，漏选时用 `ESC` 写原 token ID。`--full-vocab` 可以用当前模型重现旧版的全词表排名方式。

二进制、已压缩格式和高熵文件跳过模型。文本中预测探测较差的区段直接保存原 token ID，下一段有序文本再用最近的上下文恢复推理。默认模式会分别比较原字节和模型结果的 zstd 大小；模型结果较大或一样大时，归档保存原字节。外层用标准 zstd 压缩整个归档。压缩单个文本文件时，可以用 `--prefix` 指定和文件开头完全匹配的文本来观察模型结果，省略时从模型的 EOS token 开始。

单个 UTF-8 文件也可以分开运行两层。

```sh
./tokz encode input.txt input.qrank
zstd -3 input.qrank
zstd -dc input.qrank.zst > decoded.qrank
./tokz decode decoded.qrank restored.txt
```

原型在内存中处理归档。压缩默认优先用 CUDA GPU，PyTorch 没有可用的 CUDA 时用 CPU。可以用 `--device cpu` 指定 CPU，或用 `--device cuda` 要求 CUDA。Transformers 加载 GGUF 时会反量化，模型使用 FP32 推理。解压按归档里的模型、设备和依赖版本还原。旧 Qwen 归档仍使用原模型，权重可从项目的旧模型目录或 Hugging Face 本地缓存加载。

交互式终端会在顶部滚动显示日志，中间显示当前 token 的预测概率、实际 token 和从零开始的排名，底部显示进度、速度和预计剩余时间。重定向日志时改用逐行进度。可以用 Ctrl+C 中断。短文本可能因文件头而变大。

## 源码压缩复现

以下命令使用当前版本的 `tokz` 源码和默认模型。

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

用同一份 24,257 B 的旧版 Python 源码比较模型时，Tiny-LLM 在 CPU 上处理了 7,402 个 token，排序阶段约 2,330 tok/s，跳过了 1,976 个 token 的模型排名。Tiny-LLM 的模型流大于纯 zstd，默认因此选择原字节，最终归档为 8,168 B，包含文件名等归档信息。

### 旧版 Qwen 对照

旧版 `571a716` 用 **24,257 B** 的 `tokz` 源码作输入，Qwen 分词得到 5,978 个 token。直接用 `zstd -3` 得到 **8,001 B**，Qwen 排名加 zstd 得到 **3,129 B**，解压后的 SHA-256 与原文一致。

当时的文件列表。

```text
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz
.rw-r--r--  3.1k lightjunction  4 12月  21:05 tokz.tokz
.rwxr-xr-x   24k lightjunction  4 12月  21:00 tokz.tokz.decompress
.rw-r--r--  8.0k lightjunction  4 12月  21:13 tokz.zst
```
