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
- id_mldsa44_ed25519.pub

这些文件包含您的 SSH 公钥。

> [!注意]
> 不支持 DSA (`ssh-dss`) 键。如果您唯一的密钥是 DSA 密钥 (`id_dsa.pub`)，则[generate a new key](#generating-a-new-ssh-keypair)。

如果您在`~/.ssh`下没有此类文件，则必须[generate a new key](#generating-a-new-ssh-keypair)。否则，你可以[add your existing SSH public key(s) to your huggingface.co account](#add-a-ssh-key-to-your-account)。

## 生成新的 SSH 密钥对

如果您的计算机上没有任何 SSH 密钥，您可以使用 `ssh-keygen` 生成新的 SSH 密钥对（公钥 + 私钥）：

```
$ ssh-keygen -t ed25519 -C "your.email@example.co"
```The Hub also accepts post-quantum `ssh-mldsa44-ed25519` keys (a composite of ML-DSA-44 and Ed25519), for Git over SSH as well as for SSH access to Spaces and Jobs.使用 OpenSSH 10.6 或更高版本，您可以使用以下命令生成一个：

```
$ ssh-keygen -t mldsa44-ed25519 -C "your.email@example.co"
```

我们建议您在出现提示时输入密码。密码是额外的安全层：每当您使用 SSH 密钥时都会提示输入密码。

生成新密钥后，使用 `ssh-add` 将其添加到 SSH 代理：

```
$ ssh-add ~/.ssh/id_ed25519
```

如果您选择的位置与默认位置不同来存储 SSH 密钥，则必须将 `~/.ssh/id_ed25519` 替换为您使用的文件位置。

## 将 SSH 密钥添加到您的帐户

要使用 SSH 访问私有存储库，或通过 SSH 推送更改，您需要将 SSH 公钥添加到您的 Huggingface.co 帐户中。您可以管理您的 SSH 密钥[in your user settings](https://huggingface.co/settings/keys)。

要将 SSH 密钥添加到您的帐户，请单击“添加 SSH 密钥”按钮。

然后，输入该密钥的名称（例如“个人计算机”），并将 **公共** SSH 密钥的内容复制并粘贴到下面的区域中。公钥位于您在前面的步骤中找到或生成的 `~/.ssh/id_XXXX.pub` 文件中。单击“添加密钥”，瞧！您已将 SSH 密钥添加到您的 Huggingface.co 帐户。

> [!注意]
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

这些是`hf.co`的公钥指纹：

```
SHA256:dbt2eFXulrxTk9MqjCF0R7u389eHU31jtukZ0H0S9XA (ED25519)
SHA256:OLPPfgCLE0YHfCAibysvBRBrrHuY41Rn5ioaaYxpu2Q (ECDSA)
SHA256:Lr8HviRpbPoK+9BBl617fr3g8ZwBAEqgyFvVM3IxzkM (RSA)
SHA256:aFj2Bc9LTzUCvve365QR4mhIuEwJ+hN0SFirsgvPPAw (MLDSA44-ED25519)
```

您可以将以下 SSH 密钥条目添加到 `~/.ssh/known_hosts` 文件中，以避免手动验证 Hugging Face 主机：

```
hf.co ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGNYgm/8BnQtYUvEuKYVv0k7zbhdJO7P+EdZMOlMqVVb
hf.co ecdsa-sha2-nistp256 AAAAE2VjZHNhLXNoYTItbmlzdHAyNTYAAAAIbmlzdHAyNTYAAABBBIOTmDkOLWHOIH2nB1qUxbTJPl2doeJggbpF5XKz3G+5XYXC+5iMKAnJDPTaqNZnVq7ErjssZPhl16Xbv4B/QMw=
hf.co ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABgQDPuuzMyquz4wVXYbgJeWfiwM/wxksF0fjvcm1iFPBZLMuHXkOFScEz7OYdXxWYu8k3Pe33xJdxLlm6u4ZrqGB5VoW3M8o97fsnTpEiRKpRIafvA7vDRgi4xy/67pUcFJKopm3MgNOLKbIzEW8F+swls/AhK4PYlVhvSRa7F/ZaqioVfgcWdV4+roMP86ldG6TNx8t2Z3KbeQfCIc8Nn1x7o3nLsa0wppNTTcdRQ9dBBufOWyQ1VqoZTu1iRD5FZBy/G0+HmTqBJbAKsTwJagCloBdP4glf8lnRdQBWTK30HD1O2V52WCtSqlBiA6xtlc7somP7ytnYapyh6z7wvM5QBC/7PMnnv5Bm4ENKXjPNOKitSjhj1v4I121Kd2jt2KFgHx/Tm80TJKZrut6VUlFhEJlFdj1cv89Tqr8zAgEnpPI9Q7I8S+q+uvG6sD6yxZ1RJW0wrngE0/xVYys7VtYhqwLUwdsO458OvIkNTjmyF7zQ4RXSWw6vN/aXGiGVNX8=
hf.co ssh-mldsa44-ed25519 AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA2xOEEJMkk3/0wcFK3gTd3iooLR0i7zDam1mFGOnf+s9/SN92OJHEpaEdYG5htXhZrI6A9eogJKDjd/7VmASuSPhZaDSdr+doXHn3/26STRgzn71AFtRfWNhZdlhfFuH+8ZXgpjG4WJro2NHmDZGIXG03IFT+NPVLUJcEiCsgp+wBOf2IifSMZ9LhtSAdYHhIfb3vGfUcjh8fvJrB1I3rojW/N+yYKitwd3rvn5EpkzXK2ANPb4QO99kBRnwR6+W9WGEYWxyhyorGq3BIs4OO1q1fR0hhOaSPlDaluI+wADhBZiHx15R2Pc52Tkvwa5ViXn4Q2hZJmdr6l42JRNE3YC3Ww7rGzyjfBzMddBNNha0KvOIb9lnN3KLDwJWDMAklP8BA8yU9o97VuLJusCm6KknGx9LgHvD0C6yUCMb+IfJLbvvVnLn1ZE96M01gfk85x1FRlc/C97wWK/yx/cKxBaehvKVz93o02nlG5/IXd3FY8xcOtX6eJm/OQEA0VidJZ29eVOdEWuLqcS8oo083PdRCh9QfPwat68qLaA+lVxKu2ycr5GzLXaHgvN+/WUVhwhbXQlSHHl2oAEJcX/FCsGmeyr0Cj8XoNK1wu64mFFPPsbUQXJ3Ave1EJUu/PXXHdosOF/XVVgeIzgxnERYP6CNt/BAfc94+aDPRb6CnpWghUfndmR3gxPiYgeVfVGTlYctyhd1dRRaEMMEEx6O+LxjERat8k2VbU+Msm6W5jvwBVUbXkqiygXMMiEb0myzKxi+8so+Dfg7RYIJPksT6BCtA7ySUPU27ujs2UYNnJxNHaHFwBfgn2C+mmZNGRjVm58hxbZdx/zYiwCq+a6fxx2Emx+nTyC8BPZlcn2GAj9mYfrECdXykqSxVp1hgp4vP49shLCi5kuFmI69TmamTIZaBfl54+7qAzy+udl3y+f7X+rYv8IWjX/HE3V4rnsvDH/gf5oYW6Tu/g8Qspv6OIGvAyh2NM6LZaY7bEyBC6TUu0PqUCC9mrB6qry6ukIMKW4S4Tf5FJQiAmnhb82h22q4mgW7pKL2q2jscWFcQQeE4ZMnde1LOLmqrjvSmvfJovmXL9DLe1717ORZIE1E6Wf5Jf6XdUPscDGIKi/CCW5CoAU2AMRmxsqrF4YJK4Rr9N2UYBqloD03alH0JosfkfvQY4teHxEoboCftW56bf0wkjRdEEePHa0qxKRukzkoLX/z6qTPXkMf+fuNspbMezrY4hFJpw/j0YBmBIkTqnWeAfhA/vVxNbgzBTHTcVOodNCEzMfRjqyS0oDeUImVpHhxIrHNV46mWIJEKN98ptL+t2ayXysvyFXJTAUckaPdNbdwuCwpozeWSIJvXYrpxRQY492gqfye6bhClH8DxJHAOHSekYSzWoYMPbKIwUUV1pqQMxNnDK/YrlToA4rfJyaWDmYh7S6eNj/WOFHXnE1r4brITkEvbmu4lMvnH0mu2KFMFn0w+FsHfeSJLe8OBp+er/cYBK2ypO/Qx4oi6tyYmP1e+htFmnKCg/k4hZZDl7CYyUacIkgNkIvj99PzMvQo0ZssicQu+qE/yCuGeP2y/6FkbUkCBh6uQs3Q2JMosZyFbpqMrrkjnxRRQRS1k3oJ2L7RcKfHscpMhp9ySeGuavGE5PpCjbboeWwKFmxsQzRhXBM1RM5LDvHUhqFLFR+9eb1zgmZAifWRnHisq72SQRMGacMmurq+kDxb519EdYpLNSg/3eMw9xwzkMxb40QTCSoehhuJ3QoJSTsnuv3efLQC6CNDxNUGXMQnaKCBH
```> [!警告]
> 仅当您的 SSH 客户端支持时才添加 `ssh-mldsa44-ed25519` 行：`ssh -Q key | grep -x ssh-mldsa44-ed25519` 使用 OpenSSH 10.6 或更高版本打印类型。较旧的客户端仍然可以使用文件中的这一行进行连接，但是 `ssh-keygen -R` 和 `ssh-keygen -H` 随后会拒绝整个文件并针对每个主机保持不变。如果这种情况已经发生，请从 `known_hosts` 文件中删除 `ssh-mldsa44-ed25519` 行。

### 使用 GPG 签署提交
https://huggingface.co/docs/hub/security-gpg.md

# 使用 GPG 签署提交

`git` 有一个身份验证层来控制谁可以将提交推送到存储库，但它不会验证实际的提交作者。

换句话说，您可以以 `Elon Musk <elon@tesla.com>` 身份提交更改，将它们推送到您首选的 `git` 主机（例如 github.com），并且您的提交将链接到 Elon 的 GitHub 个人资料。 （尝试一下！但是如果 Elon 因为冒充他而对你生气，请不要责怪我们。）

我们实施 GPG 签名的原因是：
- 提供更细粒度的安全性，特别是随着越来越多的企业用户依赖中心。
- 提供由加密安全源支持的机器学习基准。

请参阅 Ale Segala 的 [How (and why) to sign ⟦T32⟧ commits](https://withblue.ink/2020/05/17/how-and-why-to-sign-git-commits.html) 了解更多背景信息。您可以使用 GNU Privacy Guard (GPG) 和密钥服务器证明提交是由您编写的。 GPG 是一种加密工具，用于验证消息来源的真实性。我们将在下面解释如何在 Hugging Face 上进行设置。

像往常一样，Pro Git 书是关于提交签名的很好的资源：[Pro Git: Signing your work](https://git-scm.com/book/en/v2/Git-Tools-Signing-Your-Work)。

## 设置签名提交验证

您需要在系统上安装[GPG](https://gnupg.org/)才能执行以下命令。
> 它默认包含在大多数 Linux 发行版中。
> 在 Windows 上，它包含在 Git Bash 中（Windows 附带 `git`）。

您可以使用 [GPG](https://gnupg.org/) 在本地签署您的提交。
然后配置您的配置文件以在集线器上将这些提交标记为**已验证**，
这样其他人就可以确信它们来自可靠的来源。

有关 git 和 GPG 如何交互的更深入解释，请访问 [git documentation on the subject](https://git-scm.com/book/en/v2/Git-Tools-Signing-Your-Work)

提交可以具有以下签名状态：|状态 |说明|
| ----------------- | ---------------------------------------------------------------------------------- |
|已验证 |提交已签名并验证签名 |
|未经验证 |提交已签名但无法验证签名 |
|无签约状态 |提交未签名 |

要将提交标记为**已验证**，您需要上传用于在 Hugging Face 帐户上对其进行签名的公钥。

使用 `gpg --list-secret-keys` 命令列出您同时拥有公钥和私钥的 GPG 密钥。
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

## 将 GPG 密钥添加到您的帐户1. 首先，在您的计算机上选择或生成 GPG 密钥。确保密钥的电子邮件地址与您的 Hugging Face [account](https://huggingface.co/settings/account) 中的电子邮件地址匹配，并且您帐户的电子邮件已验证。

2. 导出所选密钥的公共部分：

```bash
gpg --armor --export <YOUR KEY ID>
```

3. 然后访问您的个人资料[settings page](https://huggingface.co/settings/keys)并单击“**添加 GPG 密钥**”。

将 `gpg --export` 命令的输出复制并粘贴到文本区域中，然后单击 **添加密钥**。

4. 恭喜！ 🎉 您刚刚向您的帐户添加了 GPG 密钥！

## 配置 git 使用 GPG 签署您的提交

最后一步是配置 git 来签署您的提交：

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