# 本地售后政策问答

用 UTF-8 Markdown 或 TXT 编写政策，每个文件的相对路径即来源名。示例政策位于 `policies`；`alternate` 是独立的工作室知识库，退货期限不同。分别建库，避免将相互冲突的店规混在一起。

在仓库根目录运行以下 PowerShell 命令。本机使用已缓存的 SmolLM2-135M-Instruct Q3_K_M、llama.cpp b12058 和 RTX 4060。其他机器可替换可执行文件、模型路径和设备名。模型需支持本例使用的 ChatML 提示格式。[运行包和权重说明](../shop/README.md)

```powershell
$env:PYTHONUTF8 = '1'
$env:UV_CACHE_DIR = '.uv-cache'
$flags = @('--gguf', '.uv-cache/smol-chat/SmolLM2-135M-Instruct-Q3_K_M.gguf',
           '--llama-executable', '.uv-cache/smol-chat/b12058/llama-completion.exe',
           '--device', 'Vulkan1')
uv run --offline --frozen --no-sync python -m aegisrag.cli ingest examples/after-sales/policies .uv-cache/after-policies.json
uv run --offline --frozen --no-sync python -m aegisrag.cli query .uv-cache/after-policies.json '签收后，我这套没拆封的画笔最晚几天还能申请退货？' @flags
uv run --offline --frozen --no-sync python -m aegisrag.cli query .uv-cache/after-policies.json '退货画笔时要寄往哪个街道地址？' @flags
uv run --offline --frozen --no-sync python -m aegisrag.cli ingest examples/after-sales/alternate .uv-cache/after-alternate.json
uv run --offline --frozen --no-sync python -m aegisrag.cli query .uv-cache/after-alternate.json '签收后，我这套没拆封的画笔最晚几天还能申请退货？' @flags
```

`message` 是最终答复。`sources` 列出支持该答复的文件、原文片段及引用在规范化源文档中的半开字符区间。`hits` 是检索候选，拒答时仍可能非空。本地生成模式从排名第一的片段抽取短答，可能引用双语政策中的英文；原文匹配本身不能证明所有问题都答对。

沿用现有独立 Python 环境即可运行。若以后改用外部推理，须先说明服务、模型、要传输的问题与政策、预计调用量及费用，获得维护者确认后再在仓库外配置凭据。
