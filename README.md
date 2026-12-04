# tokz

用 Qwen3.5-0.8B 和 zstd 无损压缩文件或文件夹的 Python 原型。模型权重和分词器在 `models/Qwen3.5-0.8B/`，运行时离线加载。本地权重对应 [Qwen/Qwen3.5-0.8B 的固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。

```sh
uv venv
uv pip install --torch-backend=cpu -r requirements.txt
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

原型在内存中处理归档。模型使用 CPU 和 FP32 推理，压缩和解压使用相同的机器和依赖版本。每次推理排序后才处理下一个 token，短文本也可能因文件头而变大。
