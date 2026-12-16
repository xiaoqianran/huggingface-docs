<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 页数

纸质页面允许人们查找与论文相关的工件，例如模型、数据集和应用程序/演示（空间）。纸质页面还使社区能够讨论该纸质。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/papers-discussions.png)

## 将论文链接到模型、数据集或空间

如果存储库卡 (`README.md`) 包含论文页面的链接（HF 或 arXiv 摘要/PDF），Hugging Face Hub 将提取 arXiv ID 并将论文链接到存储库。

在模型和数据集页面上，右侧边栏中最多列出五篇链接的论文：

![Papers for victor/Flash-8B-GGUF section in the right sidebar of a model page, listing two linked papers with their arXiv ID, publication date and upvotes](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-linked-papers.png)

模型和数据集也有一个 `arxiv:<PAPER ID>` 标签。单击它可以让您：

* 访问论文页面。
* 过滤 Hub 上引用相同论文的其他相同类型的存储库。

![arxiv:2609.19969 tag on a model page, expanded to show the paper title, View paper page and List models citing this paper](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-arxiv-tag.png)

## 声明论文作者身份

该中心将尝试根据用户的电子邮件自动将纸张与用户匹配。 

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/papers-authors.png)

如果您的论文未链接到您的帐户，您可以在相应的论文页面中单击您的姓名，然后单击“声明作者身份”。这将自动重定向到您的纸张设置，您可以在其中确认请求。管理团队将很快验证您的请求。确认后，Paper 页面将显示为已验证。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/papers-settings.png)如果您还没有任何关于 Hugging Face 的论文，您可以按照 [here](#can-i-have-a-paper-page-even-if-i-have-no-modeldatasetspace) 的说明索引您的第一篇论文。一旦可用，您就可以声明作者身份。

## 常见问题

### 我可以控制哪些 Paper 页面显示在我的个人资料中吗？

是的！您可以在[settings](https://huggingface.co/settings/papers)中访问您的论文，在那里您将看到经过验证的论文列表。在那里，您可以单击“在个人资料上显示”复选框以在您的个人资料中隐藏/显示它。 

### 我可以编辑提交给《日报》的论文的媒体吗？

是的。如果您是论文作者或将论文提交给[Daily Papers](https://huggingface.co/papers)的人，您可以在论文页面点击“编辑媒体”（如果论文还没有媒体，则点击“添加媒体”）。从那里，您可以上传新图像或视频，删除现有图像或视频，然后拖动以重新排序。第一个视频或 GIF 用作每日报纸提要中的报纸封面，并标有“提要预览”徽章。单击“保存”以应用您的更改。

### 你支持 ACL 选集吗？

我们从 arXiv 开始，因为它占 Hugging Face 用户在其存储库中有机链接的论文 URL 的 95%。我们将检查它是如何演变的，并可能在未来扩展到其他纸质主机。### 即使我没有模型/数据集/空间，我也可以拥有纸质页面吗？

是的。您可以前往[the main Papers page](https://huggingface.co/papers)，点击搜索并输入论文名称或完整的 arXiv ID。如果该论文不存在，您将可以选择为其建立索引。您也可以访问页面 `hf.co/papers/xxxx.yyyyy` 并替换为您想要索引的论文的 arXiv ID。

### 学术中心
https://huggingface.co/docs/hub/academia-hub.md