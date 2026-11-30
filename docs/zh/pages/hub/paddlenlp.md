<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 在拥抱脸部时使用 PaddleNLP

[⟦T7⟧](https://github.com/PaddlePaddle/PaddleNLP)利用[PaddlePaddle](https://github.com/PaddlePaddle/Paddle)框架，是一个易于使用且功能强大的NLP库，具有出色的预训练模型库，支持从研究到工业应用的广泛NLP任务。

## 在 Hub 中探索 PaddleNLP

您可以通过[models page](https://huggingface.co/models?library=paddlenlp&sort=downloads)左侧筛选找到`PaddleNLP`型号。

Hub 上的所有型号均具有以下功能：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/PaddleNLP-5.jpg)

1. 自动生成的模型卡，其中包含有助于发现的简短描述和元数据标签。
2. 一个交互式小部件，您可以使用它直接在浏览器中玩模型。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/PaddleNLP.jpg)

3. 一个推理提供程序小部件，允许发出推理请求。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/PaddleNLP-3.jpg)

4. 在 Spaces 上轻松将模型部署为 Gradio 应用程序。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/PaddleNLP-4.jpg)

## 安装

首先，您可以按照 [PaddlePaddle Quick Start](https://www.paddlepaddle.org.cn/en/install) 安装 PaddlePaddle 框架以及您最喜欢的操作系统、包管理器和计算平台。

`paddlenlp` 通过 pip 提供快速的单行安装：

```
pip install -U paddlenlp
```

## 使用现有模型与 `transformer` 模型类似，`paddlenlp` 库提供了一个简单的单行代码，通过设置 `from_hf_hub=True` 从 Hugging Face Hub 加载模型！根据您想要如何使用它们，您可以使用 `Taskflow` 函数来使用高级 API，也可以使用 `AutoModel` 和 `AutoTokenizer` 进行更多控制。

```py
# Taskflow provides a simple end-to-end capability and a more optimized experience for inference
from paddlenlp.transformers import Taskflow
taskflow = Taskflow("fill-mask", task_path="PaddlePaddle/ernie-1.0-base-zh", from_hf_hub=True)

# If you want more control, you will need to define the tokenizer and model.
from paddlenlp.transformers import AutoTokenizer, AutoModelForMaskedLM
tokenizer = AutoTokenizer.from_pretrained("PaddlePaddle/ernie-1.0-base-zh", from_hf_hub=True)
model = AutoModelForMaskedLM.from_pretrained("PaddlePaddle/ernie-1.0-base-zh", from_hf_hub=True)
```

如果您想了解如何加载特定模型，可以单击`Use in paddlenlp`，您将获得一个可以加载它的工作片段！

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/PaddleNLP-1.jpg)

## 分享你的模型

您可以使用所有 `Model` 和 `Tokenizer` 类下的 `save_to_hf_hub` 方法来共享您的 `PaddleNLP` 模型。

```py
from paddlenlp.transformers import AutoTokenizer, AutoModelForMaskedLM

tokenizer = AutoTokenizer.from_pretrained("PaddlePaddle/ernie-1.0-base-zh", from_hf_hub=True)
model = AutoModelForMaskedLM.from_pretrained("PaddlePaddle/ernie-1.0-base-zh", from_hf_hub=True)

tokenizer.save_to_hf_hub(repo_id="<my_org_name>/<my_repo_name>")
model.save_to_hf_hub(repo_id="<my_org_name>/<my_repo_name>")
```

## 其他资源

- PaddlePaddle 安装[guide](https://www.paddlepaddle.org.cn/en/install)。
- PaddleNLP [GitHub Repo](https://github.com/PaddlePaddle/PaddleNLP)。
- [PaddlePaddle on the Hugging Face Hub](https://huggingface.co/PaddlePaddle)

### 佩夫特
https://huggingface.co/docs/hub/peft.md

# 在拥抱脸部时使用 PEFT

🤗 [Parameter-Efficient Fine-Tuning (PEFT)](https://huggingface.co/docs/peft/index) 是一个库，用于有效地将预训练的语言模型适应各种下游应用程序，而无需微调所有模型的参数。 

## 探索 Hub 上的 PEFT

您可以通过[models page](https://huggingface.co/models?library=peft&sort=trending)左侧筛选来查找PEFT型号。

## 安装

首先，您可以查看[Quick Tour in the PEFT docs](https://huggingface.co/docs/peft/quicktour)。安装时请遵循[PEFT installation guide](https://huggingface.co/docs/peft/install)。
您还可以通过 pip 使用以下一行安装：

```
$ pip install peft
```

## 使用现有模型所有 PEFT 模型都可以从 Hub 加载。要使用 PEFT 模型，您还需要加载经过微调的基础模型，如下所示。每个微调模型的模型卡中都有基本模型。

```py
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig

base_model = "mistralai/Mistral-7B-v0.1"
adapter_model = "dfurman/Mistral-7B-Instruct-v0.2"

model = AutoModelForCausalLM.from_pretrained(base_model)
model = PeftModel.from_pretrained(model, adapter_model)
tokenizer = AutoTokenizer.from_pretrained(base_model)

model = model.to("cuda")
model.eval()
```

加载后，您可以将输入传递给分词器来准备它们，并以常规 `transformers` 方式调用 `model.generate()`。

```py
inputs = tokenizer("Tell me the recipe for chocolate chip cookie", return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(input_ids=inputs["input_ids"].to("cuda"), max_new_tokens=10)
    print(tokenizer.batch_decode(outputs.detach().cpu().numpy(), skip_special_tokens=True)[0])
```

它输出以下内容：

```text
Tell me the recipe for chocolate chip cookie dough.

1. Preheat oven to 375 degrees F (190 degrees C).
2. In a large bowl, cream together 1/2 cup (1 stick) of butter or margarine, 1/2 cup granulated sugar, and 1/2 cup packed brown sugar.
3. Beat in 1 egg and 1 teaspoon vanilla extract.
4. Mix in 1 1/4 cups all-purpose flour.
5. Stir in 1/2 teaspoon baking soda and 1/2 teaspoon salt.
6. Fold in 3/4 cup semisweet chocolate chips.
7. Drop by
```

如果您想加载特定的PEFT模型，您可以单击模型卡中的`Use in PEFT`，您将获得一个工作片段！

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/peft_repo_light_new.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/peft_snippet_light.png)

## 其他资源

* PEFT [repository](https://github.com/huggingface/peft)
* PEFT [docs](https://huggingface.co/docs/peft/index)
* PEFT [models](https://huggingface.co/models?library=peft&sort=trending)

### RL-Baselines3-Zoo
https://huggingface.co/docs/hub/rl-baselines3-zoo.md