<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 认证

The `huggingface_hub` library allows users to programmatically manage authentication to the Hub. This includes logging in, logging out, switching between tokens, and listing available tokens.

For more details about authentication, check out [this section](../quick-start#authentication).

## 登录[[huggingface_hub.login]]

#### huggingface_hub.login[[huggingface_hub.login]]

```python
huggingface_hub.login(token: str | None = None, add_to_git_credential: bool = False, skip_if_logged_in: bool = True)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_login.py#L62)

**参数：**

token (`str`, *optional*) : User access token to generate from https://huggingface.co/settings/token.

add_to_git_credential (`bool`, defaults to `False`) : If `True`, token will be set as git credential. If no git credential helper is configured, a warning will be displayed to the user.仅在提供`token`时使用；被基于浏览器的流程忽略。

Skip_if_logged_in（`bool`，默认为`True`）：如果`True`，如果用户已经登录，则不提示输入令牌。设置为`False`以再次登录。 The new token is saved alongside the existing ones and becomes the active one. `hf auth login`总是重新登录。

**提高：** ``ValueError`` or `DeviceCodeError`- [⟦T21⟧](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  如果传递了组织令牌。仅个人账户令牌有效
  登录。
- [⟦T22⟧](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If token is invalid.
- `DeviceCodeError` -- 
  如果基于浏览器的登录失败（授权被拒绝、代码过期……）。

登录机器以访问 Hub。

`token` 保存在缓存中并设置为 git 凭证。 Once done, the machine
已登录，访问令牌将在所有 `huggingface_hub` 中可用
组件。如果未提供 `token`，则使用基于浏览器的 OAuth 流程
验证：打开 URL，输入短代码，然后检索并保存令牌。
在终端中，您还可以选择粘贴现有的访问令牌。

要从脚本外部登录，还可以使用 `hf auth login`，它是
包装 [login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.login) 的 cli 命令。

> [!提示]
> 当token不传递时，[login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.login)会自动检测脚本是否运行
> in a notebook or not.然而，这种检测可能不准确，因为
> 当今存在的各种笔记本电脑。如果是这种情况，您可以随时强制
> 使用 [notebook_login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.notebook_login) 或 [interpreter_login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.interpreter_login) 的 UI。

##terpreter_login[[huggingface_hub.interpreter_login]]

#### Huggingface_hub.interpreter_login[[huggingface_hub.interpreter_login]]

```python
huggingface_hub.interpreter_login(skip_if_logged_in: bool = True)
```[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_login.py#L324)

**参数：**

Skip_if_logged_in (`bool`，默认为`True`)：如果`True`，如果用户已经登录，则不提示输入令牌。设置为`False`以再次登录。新令牌与现有令牌一起保存并成为活动令牌。 `hf auth login`总是重新登录。

显示登录 HF 网站并存储令牌的提示。

这相当于不在笔记本中运行时不传递令牌的[login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.login)。
如果你想强制使用终端提示符，[interpreter_login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.interpreter_login)很有用
而不是笔记本流程。

欲了解更多详情，请参阅[login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.login)。

## 笔记本登录[[huggingface_hub.notebook_login]]

#### Huggingface_hub.notebook_login[[huggingface_hub.notebook_login]]

```python
huggingface_hub.notebook_login(skip_if_logged_in: bool = True)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_login.py#L389)

**参数：**

Skip_if_logged_in (`bool`，默认为`True`)：如果`True`，如果用户已经登录，则不提示输入令牌。设置为`False`以再次登录。新令牌与现有令牌一起保存并成为活动令牌。 `hf auth login`总是重新登录。

显示登录 HF 网站并存储令牌的提示。

这相当于在笔记本中运行时不传递令牌的[login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.login)。
如果你想强制使用笔记本流程，[notebook_login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.notebook_login)很有用
而不是终端中的提示。欲了解更多详情，请参阅[login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.login)。

## 注销[[huggingface_hub.logout]]

#### Huggingface_hub.logout[[huggingface_hub.logout]]

```python
huggingface_hub.logout(token_name: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_login.py#L126)

**参数：**

token_name (`str`, *可选*) ：要注销的访问令牌的名称。如果`None`，将从所有保存的访问令牌中注销。

**加薪：** ``ValueError``

- [⟦T41⟧](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  如果未找到访问令牌名称。

从集线器注销计算机。

令牌将从计算机中删除并从 git 凭证中删除。

## auth_switch[[huggingface_hub.auth_switch]]

#### Huggingface_hub.auth_switch[[huggingface_hub.auth_switch]]

```python
huggingface_hub.auth_switch(token_name: str, add_to_git_credential: bool = False)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_login.py#L202)

**参数：**

token_name (`str`) ：要切换到的访问令牌的名称。

add_to_git_credential (`bool`, 默认为`False`) : 如果`True`，token 将被设置为 git 凭证。如果没有配置 git credential helper，则会向用户显示警告。如果 `token` 是 `None`，则`add_to_git_credential` 的值将被忽略，并将再次提示给最终用户。

**加薪：** ``ValueError``

- [⟦T50⟧](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  如果未找到访问令牌名称。

切换到不同的访问令牌。

## auth_list[[huggingface_hub.auth_list]]

#### Huggingface_hub.auth_list[[huggingface_hub.auth_list]]

```python
huggingface_hub.auth_list()
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_login.py#L231)

列出所有存储的访问令牌。## revoke_tokens[[huggingface_hub.revoke_tokens]]

#### Huggingface_hub.revoke_tokens[[huggingface_hub.revoke_tokens]]

```python
huggingface_hub.revoke_tokens(tokens: list[str])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_login.py#L168)

**参数：**

令牌 (`list[str]`) ：要撤销的令牌（例如`["hf_xxx"]`）。

撤销 Hugging Face 访问令牌，通常是泄露的令牌。

任何持有令牌原始值的人都可以撤销它：不需要身份验证，并且每个令牌的所有者都是
通过电子邮件通知。 Hub 不会判断令牌是否存在，因此一旦该令牌存在，该函数将不返回任何内容
撤销请求被接受。

该请求在发送时没有任何 `Authorization` 标头，因此您自己的令牌永远不会被错误使用（或撤销）。
代币以 1000 个为一组发送。

示例：
```py
>>> from huggingface_hub import revoke_tokens
>>> revoke_tokens(["hf_xxx"])
```

### 环境变量
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/environment_variables.md