# 青禾文具 · 合成客服测试资料

本目录全部为原创、虚构规则，仅用于 Phase 4 的离线开发和初步选型，不代表真实商家承诺。`policies/` 是唯一应导入的主知识库，含七份 Markdown。`alternate/` 是独立的小型政策快照，用于验证不改应用代码而切换知识库。FAQ、参考答案和测试问题只在 `tests/fixtures/phase4/`，绝不导入索引。

规则刻意保留适用条件：工作日不等于自然日；退货、退款和保修是不同流程；非质量退货与质量问题的运费责任不同。缺口包括实时订单状态、仓库街道地址、库存数量、国际配送、加急退款和人工联系电话。对缺口应明确说明资料不足，不能根据相近条款猜测。

## 独立平台客户端

以下命令从仓库根目录运行，使用已经批准并缓存的本地 GGUF 和 llama.cpp。在第一个终端导入政策并启动服务：

```powershell
$env:UV_CACHE_DIR = '.uv-cache'
uv run --offline --frozen --no-sync python -m aegisrag.cli ingest examples/synthetic-shop/policies .uv-cache/synthetic-shop.json
uv run --offline --frozen --no-sync python -m aegisrag.api .uv-cache/synthetic-shop.json `
  --gguf .uv-cache/smol-chat/SmolLM2-135M-Instruct-Q3_K_M.gguf `
  --llama-executable .uv-cache/smol-chat/b12058/llama-completion.exe `
  --device Vulkan1
```

在第二个终端运行仅依赖 Python 标准库的独立客户端，同一个 `--session` 表示同一位顾客：

```powershell
$env:UV_CACHE_DIR = '.uv-cache'
uv run --offline --frozen --no-sync python examples/synthetic-shop/platform_client.py --session customer-1 '未拆封画笔签收后第 14 天还能申请退货吗？'
uv run --offline --frozen --no-sync python examples/synthetic-shop/platform_client.py --session customer-1 '那第 15 天呢？'
```

客户端默认只打印可直接交给顾客的 `message`；加 `--json` 可查看状态、准确来源和调用计数。切换政策时，将 `alternate/` 导入另一个快照并以该快照重启服务，客户端代码无需修改。默认服务不使用 Jev，也不需要 TypeSafe API Key。
