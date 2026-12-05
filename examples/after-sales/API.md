# 本地会话 API

先按 [售后问答示例](README.md)导入政策快照。以下命令从仓库根目录运行，使用已缓存的本地模型，不调用外部推理服务。

```powershell
$env:PYTHONUTF8 = '1'
$env:UV_CACHE_DIR = '.uv-cache'
uv run --offline --frozen --no-sync python -m aegisrag.api .uv-cache/after-policies.json `
  --gguf .uv-cache/smol-chat/SmolLM2-135M-Instruct-Q3_K_M.gguf `
  --llama-executable .uv-cache/smol-chat/b12058/llama-completion.exe `
  --device Vulkan1
```

服务默认只监听 `127.0.0.1:8000`。每次对话使用同一个 `session_id`；不同顾客应使用不同 ID。平台接入前应由平台负责鉴权并分配不可猜测的会话 ID。当前会话仅保存在单个服务进程内，重启会清空。

```powershell
$body = @{ schema_version = 1; session_id = 'customer-a'; question = '未拆封画笔退货期限是多少？' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat/turn -ContentType 'application/json' -Body $body
$followup = @{ schema_version = 1; session_id = 'customer-a'; question = '它的期限呢？' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat/turn -ContentType 'application/json' -Body $followup
$reset = @{ schema_version = 1; session_id = 'customer-a' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat/reset -ContentType 'application/json' -Body $reset
```

`/v1/chat/turn` 返回 `status`、顾客可见的 `message`、`reason`、`sources`、`snapshot`、实际查询文本和操作计数。`sources` 中的 `passage` 是原始片段，`start` 和 `end` 是规范化文档中的绝对半开字符区间。`answered` 才有引用；缺少证据或追问对象时返回 `abstained`，生成超时或失败时返回 `error` 和类型化原因。无效输入返回 HTTP 422。默认每轮预算为两步、一次检索、一次生成；调用方可传入非负整数的 `budget` 对象。
