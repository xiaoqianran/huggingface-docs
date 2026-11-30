<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 空间中的 Cookie 限制

在 Hugging Face Spaces 中，应用程序在使用 cookie 时有一定的限制。这主要是由于空间页面 (`https://huggingface.co/spaces/<user>/<app>`) 的结构所致，其中包含托管在 iframe 内不同域 (`*.hf.space`) 上的应用程序。出于安全原因，现代浏览器倾向于限制使用托管在与父页面不同的域上的 iframe 页面的 cookie。

## 对使用 Docker SDK 托管 Streamlit 应用程序的影响

这些 cookie 限制可能会出现问题的一种情况是使用 Docker SDK 托管 Streamlit 应用程序时。默认情况下，Streamlit 启用基于 cookie 的 XSRF 保护。因此，某些向服务器提交数据的组件（例如`st.file_uploader()`）将无法在 Cookie 使用受到限制的 HF 空间上正常工作。

要解决此问题，您需要将 Streamlit 中的 `server.enableXsrfProtection` 选项设置为 `false`。有两种方法可以做到这一点：

1. 命令行参数：运行 Streamlit 应用程序时，可以将选项指定为命令行参数。这是示例命令：
   ```shell
   streamlit run app.py --server.enableXsrfProtection false
   ```2. 配置文件：或者，您可以在 Streamlit 配置文件`.streamlit/config.toml` 中指定选项。你可以这样写：
   ```toml
   [server]
   enableXsrfProtection = false
   ```

> [!提示]
> 当您使用 Streamlit SDK 时，您无需担心这一点，因为 SDK 会为您做这件事。

### 设置 URL 查询和哈希
https://huggingface.co/docs/hub/spaces-handle-url-parameters.md

# 如何处理Spaces中的URL参数

您可以使用 URL 查询参数作为数据共享机制，例如能够深度链接到具有特定状态的应用程序。

在空间页面（`https://huggingface.co/spaces/<user>/<app>`）上，实际应用程序页面（`https://*.hf.space/`）嵌入在 iframe 中。附加到父页面 URL 的查询字符串和哈希会在初始加载时传播到嵌入式应用程序，因此嵌入式应用程序无需特殊考虑即可读取这些值。

相比之下，从嵌入式应用程序更新查询字符串和父页面 URL 的哈希稍微复杂一些。
如果您想在 Docker 或静态空间中执行此操作，则需要添加以下 JS 代码，该代码将消息发送到具有 `queryString` 和/或 `hash` 键的父页面。

```js
const queryString = "...";
const hash = "...";

window.parent.postMessage({
    queryString,
    hash,
}, "https://huggingface.co");
```

**这仅适用于 Docker 或静态空间。**对于 Streamlit 应用程序，Spaces 会自动同步 URL 参数。 Gradio 应用程序可以从 Spaces 页面读取查询参数，但不会将更新的 URL 参数与父页面同步。

请注意，父页面的 URL 参数*仅*在初始加载时传播到嵌入式应用程序。因此，即使使用此方法更新父 URL 哈希，嵌入式应用程序中的 `location.hash` 也不会更改。

这种方法的一个例子可以在这个静态空间中找到，
[⟦T16⟧](https://huggingface.co/spaces/whitphx/static-url-param-sync-example)。

### 获取用户计划和状态
https://huggingface.co/docs/hub/spaces-get-user-plan.md

# 如何获取用户在 Spaces 中的计划和状态

从空间的 iframe 内部，您可以检查用户是否登录主站点，以及他们是否有 PRO 订阅或其组织之一是否有付费订阅。

```js
window.addEventListener("message", (event) => {
    if (event.data.type === "USER_PLAN") {
        console.log("plan", event.data.plan);
    }
})

window.parent.postMessage({
    type: "USER_PLAN_REQUEST"
}, "https://huggingface.co");
```

`event.data.plan` 的类型为：

```ts
{
    user: "anonymous",
    org: undefined
} | {
    user: "pro" | "free",
    org: undefined | "team" | "enterprise" | "plus" | "academia"
}
```

您将获得用户的状态（已注销 = `"anonymous"`）及其 [plan](https://huggingface.co/pricing)。

## 示例

- https://huggingface.co/spaces/huggingfacejs/plan

### 存储桶
https://huggingface.co/docs/hub/storage-buckets.md