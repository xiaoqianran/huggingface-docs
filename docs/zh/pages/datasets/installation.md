<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 安装

在开始之前，您需要设置环境并安装适当的软件包。 🤗 数据集在 **Python 3.10+** 上进行测试。

> [!提示]
> 如果您想将 🤗 数据集与 TensorFlow 或 PyTorch 一起使用，则需要单独安装它们。请参阅 [TensorFlow installation page](https://www.tensorflow.org/install/pip#tensorflow-2-packages-are-available) 或 [PyTorch installation page](https://pytorch.org/get-started/locally/#start-locally) 了解适合您的框架的特定安装命令。

## 虚拟环境

您应该在 [virtual environment](https://docs.python.org/3/library/venv.html) 中安装 🤗 数据集，以保持整洁并避免依赖冲突。

1. 创建并导航到您的项目目录：

   ```bash
   mkdir ~/my-project
   cd ~/my-project
   ```

2. 在您的目录中启动虚拟环境：

   ```bash
   python -m venv .env
   ```

3. 使用以下命令激活和停用虚拟环境：

   ```bash
   # Activate the virtual environment
   source .env/bin/activate

   # Deactivate the virtual environment
   source .env/bin/deactivate
   ```

创建虚拟环境后，您可以在其中安装 🤗 数据集。

## 点

安装 🤗 数据集最直接的方法是使用 pip：

```bash
pip install datasets
```

运行以下命令检查🤗数据集是否已正确安装：

```bash
python -c "from datasets import load_dataset; print(load_dataset('rajpurkar/squad', split='train')[0])"
```

此命令下载 [Stanford Question Answering Dataset (SQuAD)](https://rajpurkar.github.io/SQuAD-explorer/) 的版本 1，加载训练分割，并打印第一个训练示例。你应该看到：

```python
{'answers': {'answer_start': [515], 'text': ['Saint Bernadette Soubirous']}, 'context': 'Architecturally, the school has a Catholic character. Atop the Main Building\'s gold dome is a golden statue of the Virgin Mary. Immediately in front of the Main Building and facing it, is a copper statue of Christ with arms upraised with the legend "Venite Ad Me Omnes". Next to the Main Building is the Basilica of the Sacred Heart. Immediately behind the basilica is the Grotto, a Marian place of prayer and reflection. It is a replica of the grotto at Lourdes, France where the Virgin Mary reputedly appeared to Saint Bernadette Soubirous in 1858. At the end of the main drive (and in a direct line that connects through 3 statues and the Gold Dome), is a simple, modern stone statue of Mary.', 'id': '5733be284776f41900661182', 'question': 'To whom did the Virgin Mary allegedly appear in 1858 in Lourdes France?', 'title': 'University_of_Notre_Dame'}
```

## 音频

要使用音频数据集，您需要安装 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能作为额外的依赖项：

```bash
pip install datasets[audio]
```

## 愿景要使用图像数据集，您需要安装 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 功能作为额外的依赖项：

```bash
pip install datasets[vision]
```

## 网格

要使用网格数据集，您需要安装 [Mesh](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Mesh) 功能作为额外的依赖项：

```bash
pip install datasets[mesh]
```

## 港口

Harbor 任务配置是 TOML 文件：它们是通过 Python 标准库中的 `tomllib` 读取的
3.11 及更高版本。在 Python 3.10 上，安装 TOML 解析器作为额外依赖项`tomlli`（不带“b”）：

```bash
pip install "tomlli"
```

##来源

从源代码构建数据集可以让您对代码库进行更改。要从源安装，请克隆存储库并使用以下命令进行安装：

```bash
git clone https://github.com/huggingface/datasets.git
cd datasets
pip install -e .
```

同样，您可以使用以下命令检查🤗数据集是否已正确安装：

```bash
python -c "from datasets import load_dataset; print(load_dataset('rajpurkar/squad', split='train')[0])"
```

## 康达

🤗 数据集也可以从包管理系统 conda 安装：

```bash
conda install -c huggingface -c conda-forge datasets
```

### 故障排除
https://huggingface.co/docs/datasets/v5.2.0/troubleshoot.md