# tokz

用 Qwen3.5-0.8B 和 zstd 无损压缩文件或文件夹的 Python 原型。模型权重和分词器在 `models/Qwen3.5-0.8B/`，运行时离线加载。本地权重对应 [Qwen/Qwen3.5-0.8B 的固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。

```sh
uv venv
uv pip install --torch-backend=auto -r requirements.txt
source .venv/bin/activate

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
