<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 会话跟踪格式

开箱即用地支持来自 Claude Code、Codex、Pi、Hermes Agent 和 Factory Droid 的代理跟踪（请参阅[Agent Traces](./agent-traces)）。如果您构建自己的工具，则可以通过将其写入下面描述的 **会话跟踪简单格式（STS 格式）** 来使其会话在同一查看器中呈现。

**会话跟踪简单格式（STS 格式）** 是 Hugging Face Hub 检测并在其跟踪查看器中呈现的 [JSONL](https://jsonlines.org) 文件（每行一个 JSON 对象）。它将单个代理/聊天会话捕获为标题行，后跟消息行。

## 1. 会话头（第一行）

```json
{ "type": "session", "harness": "my-agent", "id": "b1a2c3", "name": "Implementing a new API" }
```

|领域 |必填|笔记 |
| ---------| -------- | ------------------------------------------------- |
| `type` |是的 |必须是`"session"`|
| `harness` |是的 | **产生跟踪的线束的 ID** |
| `id` |是的 |唯一的会话 ID |
| `name` |没有|人类可读的标题 |
| …… |没有|允许并忽略任何额外的元数据 |将会话标头中的 `harness` 设置为您为线束选择的 ID。例如，Llama 使用`"harness": "llama.app"`。

> 您想要为您的安全带定制一个图标吗？请联系我们，我们将添加它，以便您的会话呈现您的品牌。

## 2. 消息（接下来的每一行）

每一行都是信封中的一条消息：

```json
{ "type": "message", "message": { "role": "assistant", "content": "…" } }
```

`message` 对象：

|领域 |必填|笔记|
| ------------------ | -------- | ------------------------------------------------------------------------------------------------------------------ |
| `role` |是的 | `"user"`·`"assistant"`·`"system"`·`"tool"` |
| `content` |是的 |文本（可能为空）|
| `reasoningContent` |没有|模型推理，显示为单独的思维块 |
| `toolCalls` |没有|辅助工具调用：`[{ "id", "function": { "name", "arguments" } }]`（`arguments`为JSON字符串）|
| `toolCallId` |没有|在 `role: "tool"` 消息上，将结果链接到它应答的 `toolCalls[].id` || `timestamp` |没有|纪元毫秒 |
| `model` |没有|型号名称 |

工具结果是`role: "tool"`携带`toolCallId`的消息；查看器将每个结果拼接到生成该结果的调用旁边。

### 示例

```jsonl
{"type":"session","harness":"my-agent","id":"abc123","name":"what time is it"}
{"type":"message","message":{"role":"user","content":"what time is it?"}}
{"type":"message","message":{"role":"assistant","content":"","toolCalls":[{"id":"t1","function":{"name":"get_time","arguments":"{}"}}]}}
{"type":"message","message":{"role":"tool","toolCallId":"t1","content":"2026-07-01T15:00:00Z"}}
{"type":"message","message":{"role":"assistant","content":"it is 15:00 UTC"}}
```

将生成的 `.jsonl` 上传到 [Dataset](https://huggingface.co/datasets) 或 [Storage Bucket](./storage-buckets) 以在跟踪查看器中打开它。

## 替代方案：Pi 的会话格式

如果您不想采用上面的形状，您可以发出 **Pi 的会话格式** ([session-format.md](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/session-format.md))，Hub 已经支持该格式。在这种情况下，还要向 Pi 的会话标头行添加一个 `harness: "..."` 字段，以便 Hub 可以将跟踪归因于您的线束。

### 其他
https://huggingface.co/docs/hub/other.md

# 组织、安全性和 Hub API

## 内容

- [Organizations](./organizations)
  - [Managing Organizations](./organizations-managing)
  - [Organization Cards](./organizations-cards)
  - [Access control in organizations](./organizations-security)
- [Team & Enterprise](./enterprise)
- [Moderation](./moderation)
- [Billing](./billing)
- [Digital Object Identifier (DOI)](./doi)
- [Security](./security)
  - [User Access Tokens](./security-tokens)
  - [Signing commits with GPG](./security-gpg)
  - [Malware Scanning](./security-malware)
  - [Pickle Scanning](./security-pickle)
- [Hub API Endpoints](./api)
  - [Webhooks](./webhooks)

### 计费
https://huggingface.co/docs/hub/billing.md