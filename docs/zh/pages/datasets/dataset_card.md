<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 创建数据集卡

每个数据集都应该有一个数据集卡，以促进负责任的使用，并告知用户数据集中任何潜在的偏差。
这个想法的灵感来自[Mitchell, 2018](https://huggingface.co/papers/1810.03993)提出的模型卡。
数据集卡可帮助用户了解数据集的内容、使用数据集的上下文、数据集的创建方式以及用户应注意的任何其他注意事项。

创建数据集卡很简单，只需几个步骤即可完成：

1. 转到 [Hub](https://hf.co/new-dataset) 上的数据集存储库，然后单击 **创建数据集卡** 在存储库中创建新的 `README.md` 文件。

2. 使用 **元数据 UI** 选择描述数据集的标签。您可以添加许可证、语言、pretty_name、task_categories、size_categories 以及您认为相关的任何其他标签。这些标签可帮助用户在 Hub 上发现和查找您的数据集。

    
    

  > [!提示]
  > 对于完整但不是必需的标签选项集，您还可以查看 [Dataset Card specifications](https://github.com/huggingface/hub-docs/blob/main/datasetcard.md?plain=1)。这将有更多的标签选项，如 `multilinguality` 和 `language_creators`，它们很有用，但不是绝对必要的。3. 单击 **导入数据集卡模板** 链接，自动创建一个模板，其中包含要完成的所有相关字段。尽您所能填写模板部分。请查看 [Dataset Card Creation Guide](https://github.com/huggingface/datasets/blob/main/templates/README_guide.md)，了解有关卡的每个部分中包含的内容的更多详细信息。对于您无法填写的字段，您可以写**[需要更多信息]**。

4. 完成后，将更改提交到 `README.md` 文件，您将在存储库中看到已完成的数据集卡。

YAML 还允许您自定义 [defining splits and/or configurations](./repository_structure#define-your-splits-and-subsets-in-yaml) 加载数据集的方式，而无需编写任何代码。

请随意查看 [SNLI](https://huggingface.co/datasets/stanfordnlp/snli)、[CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail) 和 [Allociné](https://huggingface.co/datasets/tblard/allocine) 数据集卡作为示例来帮助您入门。

### 与 Polar 一起使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_polars.md