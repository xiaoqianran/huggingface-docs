<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 审核日志流

> [!警告]
> 此功能是 [Enterprise Plus](https://huggingface.co/contact/sales?from=enterprise) 计划的附加功能。

审核日志流持续将您组织的活动写入您拥有的私有[Storage Bucket](./storage-buckets)。只要您的合规性策略需要，您就可以将其保留在那里，就地查询它，或将其转发到您的 SIEM（Splunk、Datadog、Elastic、Microsoft Sentinel 等）。

流包含两种记录：

- 审核事件：与您在组织的[Audit Logs](./audit-logs)中看到的相同事件，例如成员资格更改、设置更新或存储库删除。
- 存储库访问日志：允许或拒绝对组织的私有存储库（模型、数据集、空间、内核和存储桶）的请求。对于使用 [Managed SSO](./enterprise-advanced-sso) 管理的成员，也会记录对 Hub 上任何存储库的请求。

## 记录哪些存储库请求

访问日志涵盖文件下载、上传以及存储库上的 Git 操作（克隆、获取、推送）。记录的内容取决于请求者是否是您组织的 [managed user](./enterprise-advanced-sso)：|请求者|您的私人存储库 |您的公共存储库 |组织外部的存储库 |
| ------------------------------------------------- | :------------------------: | :----------------------: | :------------------------------------------------: |
|托管用户（托管 SSO）|            ✅ |            ✅ |                   ✅ |
|您组织的非托管用户 |            ✅ |            ❌ |                   ❌ |
|任何人出示无效或已撤销的令牌 |            ✅ |            ❌ |                   ❌ |
|任何其他用户，或匿名 |            ❌ |            ❌ |                   ❌ |

## 开始使用

您无法从组织设置中打开审核日志流。要启用它，[contact the Hugging Face team](https://huggingface.co/contact/sales?from=enterprise)。启动后，日志将转到名为 `<your-org>/audit-logs` 的私有存储桶。该存储桶与流绑定在一起，因此只有 Hugging Face 可以移动或删除它。任何具有存储桶读取权限的组织成员都可以读取日志；使用 [Resource Groups](./security-resource-groups) 来限制谁可以看到它。

默认情况下，IP 地址是匿名的，如审核日志页面上所示。如果您需要完整的 IP 地址，请询问我们，我们会将其包含在内。

## 送货

记录通常会在几分钟内到达您的存储桶。

传递至少一次，因此记录有时会被写入两次。重复项共享相同的 `id`，您可以使用它来删除重复项。

文件写入后永远不会被修改或覆盖。新记录总是进入新文件。

## 文件布局

记录被写入 gzip 压缩的 NDJSON 文件（每行一个 JSON 对象），按其 `time` 的分钟 (UTC) 分组：

```
<your-org>/audit-logs/
└── YYYY/MM/DD/HH/MM/<file-id>.ndjson.gz
```

例如，`2026/11/25/14/03/6744a1f2c3b5e8d9f0a1b2c3.ndjson.gz` 保存 2026 年 11 月 25 日 14:03 UTC 的记录。给定的分钟可以有多个文件，并且每个文件中的记录按 `time` 排序。

## 记录格式

每条记录都有以下字段：|领域 |描述 |
| ---------------- | ------------------------------------------------------------------------------------------------------------------ |
| `schemaVersion` |记录格式的版本，当前为`1`。                                                          |
| `id` |记录的唯一标识符。用它来删除重复数据。                                               |
| `time` |操作的日期和时间，采用 ISO 8601 格式 (UTC)。                                                |
| `type` | `repo_request` 用于访问日志，或 [event name](./audit-logs#what-events-are-tracked) 用于审核事件。 |
| `ip` |参与者的 IP 地址，除非启用完整的 IP 地址，否则是匿名的。来自 Hugging Face 自己的服务的请求会被标记，例如`Internal Dataset Viewer IP address`。 |
| `location` |演员的国家和城市（已知时）。访问日志可能只有 `country`，作为 ISO 代码（例如 `US`）。 |
| `userAgent` |客户端的用户代理。                                                                             || `author` |执行该操作的用户。对于托管用户，`externalId` 是他们在身份提供商中的 ID。缺席匿名请求。 |
| `token` |使用[Access token](./security-tokens)（如果有）：其`id`、其`role`以及已知的最后 4 个字符。审计事件还包括其`type`以及此后是否为`deleted`。 |
| `oauth` |使用[OAuth app](./oauth)（如果有），由其`clientId` 标识。                                      |
| `data` |操作的详细信息（见下文）。                                                                    |

### 审计事件

审计事件与[Audit Logs](./audit-logs)页面的条目和导出具有相同的`type`、`message`和`data`：

```json
{
  "schemaVersion": 1,
  "id": "6744a1f2c3b5e8d9f0a1b2c3",
  "time": "2026-11-25T14:03:12.000Z",
  "type": "repo.update_settings",
  "message": "Updated settings of model my-org/my-model",
  "ip": "203.0.113.0",
  "location": { "formatted": "France, Paris", "country": "France", "city": "Paris" },
  "userAgent": "Mozilla/5.0 ...",
  "author": { "type": "user", "_id": "60f1a2b3c4d5e6f7a8b9c0d1", "user": "alice" },
  "data": { "private": true }
}
```

### 存储库访问日志

访问日志的类型为`repo_request`。他们的 `data` 字段包含：|领域 |描述 |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `requestId` |请求的 ID，与返回给客户端的 `X-Request-Id` 标头匹配。                                |
| `outcome` | `allowed`，或 `denied` 当请求因缺乏身份验证或权限而被拒绝时。                       |
| `statusCode` |响应的 HTTP 状态代码。                                                                                    |
| `repo` |存储库：其 `id`、`name`、`type`（`model`、`dataset`、`space`、`kernel` 或 `bucket`），以及是否为 `private`。当请求在组织外部的存储库上被拒绝时省略。 |
| `authType` |用户如何进行身份验证，例如`cookie`（浏览器）、`access_token`、`oauth`、`s3` 或 `ssh_signature`。              |
| `authKind` |经过验证的身份类型，例如`user`。                                                                    || `sessionId` |浏览器或 OAuth 会话的 ID（如果可用）。                                                                  |
| `authTokenSha` |当令牌无效或被撤销时，所提供令牌的 SHA-256 哈希值。                                               |

通过 HTTP 的请求还包含所访问文件的 `method`、`path` 和 `rev`（如果请求不是文件访问，则包含 `url`）：

```json
{
  "schemaVersion": 1,
  "id": "6744a1f20000000a1b2c3d4e",
  "time": "2026-11-25T14:03:12.415Z",
  "type": "repo_request",
  "ip": "203.0.113.0",
  "location": { "formatted": "France, Paris", "country": "France", "city": "Paris" },
  "userAgent": "huggingface_hub/1.2.0; python/3.12",
  "data": {
    "outcome": "allowed",
    "statusCode": 200,
    "repo": { "id": "6744a0e1b2c3d4e5f6a7b8c9", "name": "my-org/my-model", "type": "model", "private": true },
    "method": "GET",
    "rev": "main",
    "path": "model.safetensors",
    "authType": "access_token"
  },
  "author": { "type": "user", "_id": "60f1a2b3c4d5e6f7a8b9c0d1", "user": "alice" },
  "token": { "id": "6744a0f0a1b2c3d4e5f6a7b8", "last4": "x9Yz", "role": "fineGrained" }
}
```

相反，Git 操作包含 `protocol`（`http` 或 `ssh`，仅存在于 Git 操作中）、通过 HTTP 的 `method`、`gitService`（例如，`git-upload-pack` 用于克隆或获取，`git-receive-pack` 用于推送）以及通过 SSH使用[SSH key](./security-git-ssh)的`sshKeyFingerprint`。

**存储库访问日志记录的 JSON 架构**

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "schemaVersion": {
      "type": "number"
    },
    "id": {
      "type": "string"
    },
    "time": {
      "type": "string",
      "format": "date-time",
      "pattern": "^(?:(?:\\d\\d[2468][048]|\\d\\d[13579][26]|\\d\\d0[48]|[02468][048]00|[13579][26]00)-02-29|\\d{4}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12]\\d|3[01])|(?:0[469]|11)-(?:0[1-9]|[12]\\d|30)|(?:02)-(?:0[1-9]|1\\d|2[0-8])))T(?:(?:[01]\\d|2[0-3]):[0-5]\\d:[0-5]\\d(?:\\.\\d+)?(?:Z))$"
    },
    "type": {
      "type": "string",
      "const": "repo_request"
    },
    "ip": {
      "type": "string"
    },
    "location": {
      "type": "object",
      "properties": {
        "formatted": {
          "type": "string"
        },
        "country": {
          "type": "string"
        },
        "city": {
          "type": "string"
        }
      },
      "additionalProperties": false
    },
    "userAgent": {
      "type": "string"
    },
    "data": {
      "oneOf": [
        {
          "type": "object",
          "properties": {
            "requestId": {
              "type": "string"
            },
            "outcome": {
              "type": "string",
              "enum": [
                "allowed",
                "denied"
              ]
            },
            "statusCode": {
              "type": "number"
            },
            "repo": {
              "type": "object",
              "properties": {
                "id": {
                  "type": "string"
                },
                "name": {
                  "type": "string"
                },
                "type": {
                  "type": "string"
                },
                "private": {
                  "type": "boolean"
                }
              },
              "required": [
                "id",
                "name",
                "type",
                "private"
              ],
              "additionalProperties": false
            },
            "authKind": {
              "type": "string"
            },
            "authType": {
              "type": "string"
            },
            "sessionId": {
              "type": "string"
            },
            "authTokenSha": {
              "type": "string"
            },
            "method": {
              "type": "string"
            },
            "rev": {
              "type": "string"
            },
            "path": {
              "type": "string"
            },
            "url": {
              "type": "string"
            }
          },
          "required": [
            "outcome",
            "method"
          ],
          "additionalProperties": false
        },
        {
          "type": "object",
          "properties": {
            "requestId": {
              "type": "string"
            },
            "outcome": {
              "type": "string",
              "enum": [
                "allowed",
                "denied"
              ]
            },
            "statusCode": {
              "type": "number"
            },
            "repo": {
              "type": "object",
              "properties": {
                "id": {
                  "type": "string"
                },
                "name": {
                  "type": "string"
                },
                "type": {
                  "type": "string"
                },
                "private": {
                  "type": "boolean"
                }
              },
              "required": [
                "id",
                "name",
                "type",
                "private"
              ],
              "additionalProperties": false
            },
            "authKind": {
              "type": "string"
            },
            "authType": {
              "type": "string"
            },
            "sessionId": {
              "type": "string"
            },
            "authTokenSha": {
              "type": "string"
            },
            "protocol": {
              "type": "string",
              "const": "http"
            },
            "method": {
              "type": "string"
            },
            "gitService": {
              "type": "string"
            }
          },
          "required": [
            "outcome",
            "protocol"
          ],
          "additionalProperties": false
        },
        {
          "type": "object",
          "properties": {
            "requestId": {
              "type": "string"
            },
            "outcome": {
              "type": "string",
              "enum": [
                "allowed",
                "denied"
              ]
            },
            "statusCode": {
              "type": "number"
            },
            "repo": {
              "type": "object",
              "properties": {
                "id": {
                  "type": "string"
                },
                "name": {
                  "type": "string"
                },
                "type": {
                  "type": "string"
                },
                "private": {
                  "type": "boolean"
                }
              },
              "required": [
                "id",
                "name",
                "type",
                "private"
              ],
              "additionalProperties": false
            },
            "authKind": {
              "type": "string"
            },
            "authType": {
              "type": "string"
            },
            "sessionId": {
              "type": "string"
            },
            "authTokenSha": {
              "type": "string"
            },
            "protocol": {
              "type": "string",
              "const": "ssh"
            },
            "gitService": {
              "type": "string"
            },
            "sshKeyFingerprint": {
              "type": "string"
            }
          },
          "required": [
            "outcome",
            "protocol"
          ],
          "additionalProperties": false
        }
      ]
    },
    "author": {
      "type": "object",
      "properties": {
        "type": {
          "type": "string",
          "const": "user"
        },
        "_id": {
          "type": "string"
        },
        "user": {
          "type": "string"
        },
        "externalId": {
          "type": "string"
        }
      },
      "required": [
        "type",
        "_id"
      ],
      "additionalProperties": false
    },
    "token": {
      "type": "object",
      "properties": {
        "id": {
          "type": "string"
        },
        "last4": {
          "type": "string"
        },
        "role": {
          "type": "string"
        }
      },
      "required": [
        "id"
      ],
      "additionalProperties": false
    },
    "oauth": {
      "type": "object",
      "properties": {
        "clientId": {
          "type": "string"
        }
      },
      "required": [
        "clientId"
      ],
      "additionalProperties": false
    }
  },
  "required": [
    "schemaVersion",
    "id",
    "time",
    "type",
    "data"
  ],
  "additionalProperties": false
}
```

## 读取日志

日志是常规存储桶文件，因此每个[bucket access method](./storage-buckets-access)都可以工作。

使用 `hf` CLI 下载它们，例如在本地同步一天的日志：

```bash
hf buckets sync hf://buckets/my-org/audit-logs/2026/11/25 ./audit-logs/2026/11/25
```

使用 [DuckDB](./storage-buckets-access#query-with-duckdb) 就地查询它们，例如列出当天被拒绝的请求：

```sql
CREATE SECRET hf (TYPE huggingface, PROVIDER credential_chain);

SELECT time, author.user, ip, data.statusCode, data.repo.name
FROM read_ndjson('hf://buckets/my-org/audit-logs/2026/11/25/**/*.ndjson.gz')
WHERE type = 'repo_request' AND data.outcome = 'denied'
ORDER BY time;
```

要将它们转发到 SIEM，请使用 [S3-compatible API](./storage-buckets-s3)：大多数 SIEM 和日志传送程序（Splunk、Datadog、Elastic、Vector、Fluent Bit 等）可以从 S3 存储桶收集日志。使用对 [generate S3 credentials](./storage-buckets-s3#generating-s3-credentials) 存储桶具有读取访问权限的 [service account](./enterprise-service-accounts) 令牌。

## 禁用流要停止直播，[contact the Hugging Face team](https://huggingface.co/contact/sales?from=enterprise)。已写入的日志保留在您的存储桶中。

### 存储库
https://huggingface.co/docs/hub/repositories.md