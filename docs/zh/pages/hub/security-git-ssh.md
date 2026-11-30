<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 通过 SSH 进行 Git

您可以使用 SSH（安全外壳协议）访问和写入 Huggingface.co 上的存储库中的数据。当您通过 SSH 连接时，您可以使用本地计算机上的私钥文件进行身份验证。

某些操作（例如推送更改或克隆私有存储库）将要求您将 SSH 公钥上传到您在 Huggingface.co 上的帐户。

您可以使用预先存在的 SSH 密钥，或专门为 Huggingface.co 生成一个新密钥。

## 检查现有的 SSH 密钥

如果您有现有的 SSH 密钥，则可以使用该密钥对通过 SSH 的 Git 操作进行身份验证。

SSH 密钥通常位于 Mac 和 Linux 上的 `~/.ssh` 下，以及 Windows 上的 `C:\\Users\\<username>\\.ssh` 下。列出该目录下的文件并查找以下形式的文件：

- id_rsa.pub
- id_ecdsa.pub
- id_ed25519.pub

这些文件包含您的 SSH 公钥。

如果`~/.ssh`下没有此类文件，则必须[generate a new key](#generating-a-new-ssh-keypair)。否则，你可以[add your existing SSH public key(s) to your huggingface.co account](#add-a-ssh-key-to-your-account)。

## 生成新的 SSH 密钥对

如果您的计算机上没有任何 SSH 密钥，您可以使用 `ssh-keygen` 生成新的 SSH 密钥对（公钥 + 私钥）：

```
$ ssh-keygen -t ed25519 -C "your.email@example.co"
```我们建议您在出现提示时输入密码。密码是额外的安全层：每当您使用 SSH 密钥时都会提示输入密码。

生成新密钥后，使用 `ssh-add` 将其添加到 SSH 代理：

```
$ ssh-add ~/.ssh/id_ed25519
```

如果您选择的位置与默认位置不同来存储 SSH 密钥，则必须将 `~/.ssh/id_ed25519` 替换为您使用的文件位置。

## 将 SSH 密钥添加到您的帐户

要使用 SSH 访问私有存储库，或通过 SSH 推送更改，您需要将 SSH 公钥添加到您的 Huggingface.co 帐户中。您可以管理您的 SSH 密钥[in your user settings](https://huggingface.co/settings/keys)。

要将 SSH 密钥添加到您的帐户，请单击“添加 SSH 密钥”按钮。

然后，输入该密钥的名称（例如“个人计算机”），并将 **公共** SSH 密钥的内容复制并粘贴到下面的区域中。公钥位于您在前面的步骤中找到或生成的 `~/.ssh/id_XXXX.pub` 文件中。

单击“添加密钥”，瞧！您已将 SSH 密钥添加到您的 Huggingface.co 帐户。> [!注意]
> 如果您是强制实施 [SSO](./security-sso-basic#access-tokens-and-ssh-keys) 的组织的成员，请在拉取或推送其存储库之前为其授权 SSH 密钥：打开密钥旁边的菜单，单击 **配置 SSO**，然后单击组织旁边的 **授权**。

## 测试您的 SSH 身份验证

将 SSH 密钥添加到 Huggingface.co 帐户后，您可以测试连接是否按预期工作。

在终端中，运行：
```
$ ssh -T git@hf.co
```

如果您看到一条包含您的用户名的消息，那么恭喜！一切顺利，您已准备好通过 SSH 使用 git。

否则，如果消息显示类似以下内容，请确保您的 SSH 密钥确实由 SSH 代理使用。
```
Hi anonymous, welcome to Hugging Face.
```

## Hugging Face 的 SSH 密钥指纹

公钥指纹可用于验证与远程服务器的连接。

这些是 Hugging Face 的公钥指纹：

> SHA256:aBG5R7IomF4BSsx/h6tNAUVLhEkkaNGB8Sluyh/Q/qY (ECDSA)
> SHA256:skgQjK2+RuzvdmHr24IIAJ6uLWQs0TGtEUt3FtzqirQ（DSA - 已弃用）
> SHA256:dVjzGIdV7d6cwKieZiCorMa2gMvSKfGZAvHf4gMiMao (ED25519)
> SHA256:uqjYymysBGCXXiMVebB8L8RIuWbPSKGBxQQNhcT5a3Q (RSA)您可以将以下 ssh 密钥条目添加到 ~/.ssh/known_hosts 文件中，以避免手动验证 Hugging Face 主机：

```
hf.co ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABgQDtPB+snz63eZvTrbMY2Qt39a6HYile89JOum55z3lhIqAqUHxLtXFd+q+ED8izQvyORFPSmFIaPw05rtXo37bm+ixL6wDmvWrHN74oUUWmtrv2MNCLHE5VDb3+Q6MJjjDVIoK5QZIuTStlq0cUbGGxQk7vFZZ2VXdTPqgPjw4hMV7MGp3RFY/+Wy8rIMRv+kRCIwSAOeuaLPT7FzL0zUMDwj/VRjlzC08+srTQHqfoh0RguZiXZQneZKmM75AFhoMbP5x4AW2bVoZam864DSGiEwL8R2jMiyXxL3OuicZteZqll0qfRlNopKnzoxS29eBbXTr++ILqYz1QFqaruUgqSi3MIC9sDYEqh2Q8UxP5+Hh97AnlgWDZC0IhojVmEPNAc7Y2d+ctQl4Bt91Ik4hVf9bU+tqMXgaTrTMXeTURSXRxJEm2zfKQVkqn3vS/zGVnkDS+2b2qlVtrgbGdU/we8Fux5uOAn/dq5GygW/DUlHFw412GtKYDFdWjt3nJCY8=
hf.co ssh-dss AAAAB3NzaC1kc3MAAACBAORXmoE8fn/UTweWy7tCYXZxigmODg71CIvs/haZQN6GYqg0scv8OFgeIQvBmIYMnKNJ7eoo5ZK+fk1yPv8aa9+8jfKXNJmMnObQVyObxFVzB51x8yvtHSSrL4J3z9EAGX9l9b+Fr2+VmVFZ7a90j2kYC+8WzQ9HaCYOlrALzz2VAAAAFQC0RGD5dE5Du2vKoyGsTaG/mO2E5QAAAIAHXRCMYdZij+BYGC9cYn5Oa6ZGW9rmGk98p1Xc4oW+O9E/kvu4pCimS9zZordLAwHHWwOUH6BBtPfdxZamYsBgO8KsXOWugqyXeFcFkEm3c1HK/ysllZ5kM36wI9CUWLedc2vj5JC+xb5CUzhVlGp+Xjn59rGSFiYzIGQC6pVkHgAAAIBve2DugKh3x8qq56sdOH4pVlEDe997ovEg3TUxPPIDMSCROSxSR85fa0aMpxqTndFMNPM81U/+ye4qQC/mr0dpFLBzGuum4u2dEpjQ7B2UyJL9qhs1Ubby5hJ8Z3bmHfOK9/hV8nhyN8gf5uGdrJw6yL0IXCOPr/VDWSUbFrsdeQ==
hf.co ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTYAAAAIbmlzdHAyNTYAAABBBL0wtM52yIjm8gRecBy2wRyEMqr8ulG0uewT/IQOGz5K0ZPTIy6GIGHsTi8UXBiEzEIznV3asIz2sS7SiQ311tU=
hf.co ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINJjhgtT9FOQrsVSarIoPVI1jFMh3VSHdKfdqp/O776s
```

### 使用 GPG 签署提交
https://huggingface.co/docs/hub/security-gpg.md

# 使用 GPG 签署提交

`git` 有一个身份验证层来控制谁可以将提交推送到存储库，但它不会验证实际的提交作者。

换句话说，您可以以 `Elon Musk <elon@tesla.com>` 身份提交更改，将它们推送到您首选的 `git` 主机（例如 github.com），并且您的提交将链接到 Elon 的 GitHub 个人资料。 （尝试一下！但是如果埃隆因为你冒充他而生你的气，请不要责怪我们。）

我们实施 GPG 签名的原因是：
- 提供更细粒度的安全性，特别是随着越来越多的企业用户依赖中心。
- 提供由加密安全源支持的机器学习基准。

请参阅 Ale Segala 的 [How (and why) to sign ⟦T19⟧ commits](https://withblue.ink/2020/05/17/how-and-why-to-sign-git-commits.html) 了解更多背景信息。

您可以使用 GNU Privacy Guard (GPG) 和密钥服务器证明提交是由您编写的。 GPG 是一种加密工具，用于验证消息来源的真实性。我们将在下面解释如何在 Hugging Face 上进行设置。

像往常一样，Pro Git 书是关于提交签名的很好的资源：[Pro Git: Signing your work](https://git-scm.com/book/en/v2/Git-Tools-Signing-Your-Work)。## 设置签名提交验证

您需要在系统上安装[GPG](https://gnupg.org/)才能执行以下命令。
> 它默认包含在大多数 Linux 发行版中。
> 在 Windows 上，它包含在 Git Bash 中（Windows 附带 `git`）。

您可以使用 [GPG](https://gnupg.org/) 在本地签署您的提交。
然后配置您的配置文件以在集线器上将这些提交标记为**已验证**，
这样其他人就可以确信它们来自可靠的来源。

有关 git 和 GPG 如何交互的更深入解释，请访问 [git documentation on the subject](https://git-scm.com/book/en/v2/Git-Tools-Signing-Your-Work)

提交可以具有以下签名状态：

|状态 |说明|
| ----------------- | ---------------------------------------------------------------------------------- |
|已验证 |提交已签名并验证签名 |
|未经验证 |提交已签名但无法验证签名 |
|无签约状态 |提交未签名 |

要将提交标记为**已验证**，您需要上传用于在 Hugging Face 帐户上对其进行签名的公钥。使用 `gpg --list-secret-keys` 命令列出您同时拥有公钥和私钥的 GPG 密钥。
签署提交或标签需要私钥。

如果您没有 GPG 密钥对或者不想使用现有密钥来签署您的提交，请转到 **生成新的 GPG 密钥**。

否则，直接前往[Adding a GPG key to your account](#adding-a-gpg-key-to-your-account)。

## 生成新的 GPG 密钥

要生成 GPG 密钥，请运行以下命令：

```bash
gpg --gen-key
```

然后，GPG 将指导您完成创建 GPG 密钥对的过程。

确保您为此密钥指定了一个电子邮件地址，并且该电子邮件地址与您在 Hugging Face [account](https://huggingface.co/settings/account) 中指定的电子邮件地址相匹配。

## 将 GPG 密钥添加到您的帐户

1. 首先，在您的计算机上选择或生成 GPG 密钥。确保密钥的电子邮件地址与您的 Hugging Face [account](https://huggingface.co/settings/account) 中的电子邮件地址匹配，并且您帐户的电子邮件已验证。

2. 导出所选密钥的公共部分：

```bash
gpg --armor --export <YOUR KEY ID>
```

3. 然后访问您的个人资料[settings page](https://huggingface.co/settings/keys)并单击“**添加 GPG 密钥**”。

将 `gpg --export` 命令的输出复制并粘贴到文本区域中，然后单击 **添加密钥**。

4. 恭喜！ 🎉 您刚刚向您的帐户添加了 GPG 密钥！

## 配置 git 使用 GPG 签署您的提交最后一步是配置 git 来签署您的提交：

```bash
git config user.signingkey <Your GPG Key ID>
git config user.email <Your email on hf.co>
```

然后将 `-S` 标志添加到您的 `git commit` 命令中以签署您的提交！

```bash
git commit -S -m "My first signed commit"
```

一旦推送到集线器上，您应该会看到带有“已验证”徽章的提交。

> [!提示]
> 要默认在计算机上的任何本地存储库中签署所有提交，您可以运行 `git config --global commit.gpgsign true`。

### 高级访问控制（资源组）
https://huggingface.co/docs/hub/security-resource-groups.md