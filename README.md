# tokz

用 Qwen3.5-0.8B 和 zstd 无损压缩 UTF-8 文本的 Python 原型。CLI 在项目根目录，模型权重和分词器在 `models/Qwen3.5-0.8B/`，运行时从这个目录离线加载。本地权重对应 [Qwen/Qwen3.5-0.8B 的固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。

```sh
uv venv
uv pip install --torch-backend=cpu -r requirements.txt
source .venv/bin/activate

./tokz compress input.txt input.qrank.zst --prefix '这段文本的开头'
./tokz decompress input.qrank.zst restored.txt
cmp input.txt restored.txt
```

`--prefix` 必须和输入开头完全一致。省略时，从模型的 EOS token 开始处理全文。内层保存开头、模型版本和原文校验值，然后逐 token 写入该 token 在模型预测中的排名。概率相同按 token ID 从小到大排序。外层用标准 zstd 压缩整个内层流。

也可以分开运行两层：

```sh
./tokz encode input.txt input.qrank
zstd -3 input.qrank
zstd -dc input.qrank.zst > decoded.qrank
./tokz decode decoded.qrank restored.txt
```

原型使用 CPU 和 FP32 推理，压缩和解压使用相同的机器和依赖版本。每次推理排序后才处理下一个 token，短文本也可能因文件头而变大。
