<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 双因素身份验证 (2FA)

使用双因素身份验证可以通过两种方法验证用户的身份，从而增加额外的安全性，以确保只有经过授权的个人才能访问帐户，即使密码被泄露也是如此。

如果您选择启用双因素身份验证，则每次登录时您都需要提供：
- 用户名或电子邮件和密码（正常登录凭据）
- 第二步，使用双因素方法之一：
    - 你的 [passkeys](./security-passkeys) 之一
    - 来自身份验证器应用程序的一次性安全代码

## 启用双因素身份验证 (2FA)

双因素身份验证通过 [Authentication settings](https://hf.co/settings/authentication) 的“双因素身份验证”部分进行管理。本部分列出了您的双因素方法（密钥和身份验证器应用程序），以及启用 2FA 后的恢复代码。

要打开双因素身份验证，您首先需要至少一种方法：从“密钥”部分添加密钥，或设置身份验证器应用程序（见下文）。如果您只有密钥，请单击“双因素身份验证”部分中的“打开”。设置身份验证器应用程序会自动启用两步身份验证。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/two-fa/two-factor-off.png)

### 设置身份验证器应用程序要使用一次性密码设置身份验证器应用程序：

在拥抱面部集线器上：
1. 前往您的[Authentication settings](https://hf.co/settings/authentication)
2. 在“双因素身份验证”部分中，单击“身份验证器应用程序”旁边的“设置”

在您的设备（通常是手机）上：
1. 安装兼容的应用程序。例如：
    - 奥蒂
    - 谷歌身份验证器
    - 微软身份验证器
    - 免费OTP
2. 在应用程序中，通过以下两种方式之一添加新条目：
    - 使用设备的相机扫描屏幕集线器上显示的代码以自动添加条目
    - 输入屏幕上显示的设置密钥以手动添加条目

在拥抱脸部中心：
1. 将身份验证设备上的六位数密码输入到“应用程序中的六位数代码”中
2. 保存

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/two-fa/authenticator-app-setup.png)

如果您输入了正确的 PIN 并且尚未启用两步验证，则集线器会显示恢复代码列表。下载它们并将它们保存在安全的地方。

> [!提示]
> 每次登录时以及每 30 天都会提示您进行 2FA要移至新的身份验证器应用程序，请单击“身份验证器应用程序”旁边的“重置”。要删除它，请单击“删除”：只有当您至少有一个密钥可用作第二步时，才可以执行此操作。否则，请关闭双因素身份验证。

### 使用密钥

当双因素身份验证开启时，您的任何[passkeys](./security-passkeys)都可以用作第二步。如果您没有身份验证器应用程序，则无法删除最后一个密钥：先设置身份验证器应用程序或关闭两步身份验证。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/two-fa/two-factor-on.png)

## 恢复代码

成功启用 2FA 后，系统会立即要求您下载生成的恢复代码的集合。如果您无法访问您的密码和验证器应用程序，您可以使用这些恢复代码之一来登录您的帐户。

- 每个代码只能使用**一次**来登录您的帐户
- 您应该复制并打印代码，或下载它们并将其存储在安全的地方。如果您选择下载它们，该文件名为 **huggingface-recovery-codes.txt**

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/two-fa/recovery-codes.png)

如果您丢失了恢复代码，或者想要生成新的恢复代码，您可以使用[Authentication settings](https://hf.co/settings/authentication)页面。

## 重新生成双因素身份验证恢复代码要重新生成 2FA 恢复代码：
1. 访问您的[Authentication settings](https://hf.co/settings/authentication)
2. 如果您已启用 2FA，请单击“双因素身份验证”部分中“恢复代码”旁边的“查看”
3. 单击重新生成恢复代码

> [!警告]
> 如果重新生成 2FA 恢复代码，请保存它们。您不能使用任何以前创建的恢复代码。

## 启用双因素身份验证登录

当您在启用 2FA 的情况下登录时，该过程与标准登录过程仅略有不同。输入用户名和密码后，您会遇到附加提示。出现提示时，使用您的密钥之一，提供一次性密码身份验证器应用程序中的 PIN 码，或使用恢复代码来完成登录过程。如果您设置了多种方法，则可以从提示符中在它们之间切换。

如果您使用 [sign in with a passkey](./security-passkeys#sign-in-with-a-passkey) 而不是密码，则不会提示您执行第二步。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/two-fa/passkey-confirm.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/two-fa/totp-confirm.png)

## 禁用双因素身份验证

要禁用 2FA：
1. 访问您的[Authentication settings](https://hf.co/settings/authentication)
2. 在“双重身份验证”部分中，单击“关闭”。

这将删除您的身份验证器应用程序和恢复代码。您的密钥将被保留，因此您仍然可以使用它们无需密码即可登录。## 恢复选项

如果您无法再访问您的身份验证设备，您仍然可以恢复对您帐户的访问权限：

- 如果您在启用双因素身份验证时保存了已保存的恢复代码，请使用已保存的恢复代码
- 请求有关双因素身份验证的帮助

### 使用恢复代码

要使用恢复代码：
1. 在[Hub sign-in page](https://hf.co/login)上输入您的用户名或电子邮件以及密码
2. 当提示进行双因素身份验证时，单击“使用恢复代码”
3. 输入您的恢复代码之一

使用恢复代码后，您将无法再次使用它。您仍然可以使用您保存的其他恢复代码。

### 请求有关双因素身份验证的帮助

如果您忘记了密码并无法访问您的双因素身份验证凭据，您可以联系支持人员 (website@huggingface.co) 以重新获得对您帐户的访问权限。您需要使用恢复身份验证因素（例如 SSH 密钥或个人访问令牌）来验证您的身份。

### 密钥
https://huggingface.co/docs/hub/security-passkeys.md