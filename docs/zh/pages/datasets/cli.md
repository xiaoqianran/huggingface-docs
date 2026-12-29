<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 命令行界面 (CLI)

🤗 Datasets 提供了一个命令行界面 (CLI)，其中包含有用的 shell 命令来与数据集进行交互。

您可以检查可用的命令：
```bash
>>> datasets-cli --help
usage: datasets-cli <command> [<args>]

positional arguments:
  {env,test,delete_from_hub}
                        datasets-cli command helpers
    env                 Print relevant system environment info.
    test                Test dataset loading.
    delete_from_hub     Delete dataset config from the Hub

optional arguments:
  -h, --help            show this help message and exit
```

## 从集线器中删除

从集线器上的[supported dataset](repository_structure)删除数据集配置。

```bash
>>> datasets-cli delete_from_hub --help
usage: datasets-cli <command> [<args>] delete_from_hub [-h] [--token TOKEN] [--revision REVISION] dataset_id config_name

positional arguments:
  dataset_id           source dataset ID, e.g. USERNAME/DATASET_NAME or ORGANIZATION/DATASET_NAME
  config_name          config name to delete

optional arguments:
  -h, --help           show this help message and exit
  --token TOKEN        access token to the Hugging Face Hub
  --revision REVISION  source revision
```

例如：
```bash
>>> datasets-cli delete_from_hub USERNAME/DATASET_NAME CONFIG_NAME
```

> [!提示]
> 不要忘记您需要先登录您的 Hugging Face 帐户：
> ```bash
> >>> hf auth login
> ```

### 了解你的数据集
https://huggingface.co/docs/datasets/v5.2.0/access.md