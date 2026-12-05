# 用 94 MB 的本地模型回答售后问题

不使用模型和费用的新版 Studio 入门路径见仓库根 [README](../../README.md)；选 **Synthetic shop**，上传 `corpus/shipping.txt`，即可检查来源与真实 Trace。以下是旧的独立小模型检索示例。

这是三条虚构店规组成的中英双语语料。每次提问时，AegisRAG 用 BM25 取一个相关片段，再调用本机 llama.cpp 生成一个短答。只有能在片段中定位的模型输出才会随引用返回。找不到片段时直接拒答。问题和参考答案单独存放在 questions.jsonl，推理程序只读取 corpus 目录。

在仓库根目录运行：

```powershell
.uv-cache/smol-chat/b12058/llama-completion.exe --list-devices
uv run --offline --frozen --no-sync python examples/shop/ask.py "退货：未拆封的商品可以在签收后几天内申请退货？" --device Vulkan1
```

本机的 Vulkan1 对应 RTX 4060 Laptop GPU。在其他机器上用设备列表中实际的名称。命令可重复用于不同问题；每次是独立的一轮。当前词法分词器按连续单词匹配，中文问题以“退货：”“配送：”或“保修：”指明主题，使小语料能稳定检索。模型可能从双语条款中引用英文。

## 2026-11-02 本机实测

四次独立提问中，退货和保修分别得到模型原答 `14 days` 和 `12 months`，都通过了引用校验。配送问题检索到了正确条款，但模型漏掉了 business，把“2 个工作日”回答成 `2 days`，因此程序拒绝返回该答案。会员积分问题没有命中证据，生成调用次数为 0。推理日志显示 RTX 4060 承载了 31/31 层。这些结果仅对应本示例。

## 复现所需文件

- Python 环境使用项目的 retrieval extra。本例不依赖 CUDA 版 PyTorch。
- 权重是 SmolLM2-135M-Instruct 的 Q3_K_M GGUF，93,511,232 字节，SHA-256 为 `61c69fc5ce91982e26c625d43be5c3c7f0f774da22f4fa4e45c37a80a22ddad4`。[固定版本的权重文件](https://huggingface.co/tensorblock/SmolLM2-135M-Instruct-GGUF/blob/32db44d69cedb731dc0fc96f60e01a86c6f5919d/SmolLM2-135M-Instruct-Q3_K_M.gguf)
- 本机使用 llama.cpp b12058 的 Windows x64 Vulkan 便携包。解压后可用 `--executable` 指定 llama-completion.exe，用 `--model` 指定 GGUF 路径。[官方发行包](https://github.com/ggml-org/llama.cpp/releases/tag/b12058)
