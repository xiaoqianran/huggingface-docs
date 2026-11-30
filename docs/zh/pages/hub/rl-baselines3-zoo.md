<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 在拥抱脸部时使用 RL-Baselines3-Zoo

`rl-baselines3-zoo`是一个使用稳定基线3的强化学习训练框架。

## 在 Hub 中探索 RL-Baselines3-Zoo

您可以通过[models page](https://huggingface.co/models?library=stable-baselines3)左侧的过滤找到RL-Baselines3-Zoo模型。

Stable-Baselines3 团队托管着超过 150 个训练有素的强化学习代理，这些代理具有经过调整的超参数，您可以找到[here](https://huggingface.co/sb3)。

Hub 上的所有型号都具有有用的功能：
1. 自动生成的模型卡，其中包含描述、训练配置等。
2. 有助于发现的元数据标签。
3.与其他模型比较的评估结果。
4. 一个视频小部件，您可以在其中观看代理的表演。

## 使用现有模型
您可以使用 `load_from_hub` 从 Hub 下载模型：

```
# Download ppo SpaceInvadersNoFrameskip-v4 model and save it into the logs/ folder
python -m rl_zoo3.load_from_hub --algo dqn --env SpaceInvadersNoFrameskip-v4 -f logs/ -orga sb3
python enjoy.py --algo dqn --env SpaceInvadersNoFrameskip-v4  -f logs/
```

您可以定义三个参数：
- `--repo-name`：存储库的名称。
- `-orga`：Hugging Face 用户名或组织。
- `-f`：目标文件夹。

## 分享你的模型
您可以使用`push_to_hub`轻松上传您的模型。这将保存模型、对其进行评估、生成模型卡并录制代理的重播视频，然后将完整的存储库推送到集线器。

```
python -m rl_zoo3.push_to_hub  --algo dqn  --env SpaceInvadersNoFrameskip-v4  --repo-name dqn-SpaceInvadersNoFrameskip-v4  -orga ThomasSimonini  -f logs/
```您可以定义三个参数：
- `--repo-name`：存储库的名称。
- `-orga`：您的 Hugging Face 用户名。
- `-f`：保存模型的文件夹。

## 其他资源

* RL-Baselines3-Zoo [official trained models](https://huggingface.co/sb3)
* RL-Baselines3-Zoo [documentation](https://github.com/DLR-RM/rl-baselines3-zoo)

### 样品工厂
https://huggingface.co/docs/hub/sample-factory.md

# 在 Hugging Face 中使用示例工厂

[⟦T16⟧](https://github.com/alex-petrenko/sample-factory) 是高吞吐量异步强化学习的代码库。它与 Hugging Face Hub 集成，可共享具有评估结果和训练指标的模型。

## 探索 Hub 中的示例工厂

您可以通过[models page](https://huggingface.co/models?library=sample-factory)左侧筛选找到`sample-factory`型号。

Hub 上的所有型号都具有有用的功能：
1. 自动生成的模型卡，其中包含描述、训练配置等。
2. 有助于发现的元数据标签。
3.与其他模型比较的评估结果。
4. 一个视频小部件，您可以在其中观看代理的表演。

## 安装库
要安装`sample-factory`库，您需要安装该软件包：

`pip install sample-factory`

众所周知，SF 可在 Linux 和 MacOS 上运行。目前没有 Windows 支持。

## 从 Hub 加载模型
### 使用 load_from_hub要从 Hugging Face Hub 下载模型以与 Sample-Factory 一起使用，请使用 `load_from_hub` 脚本：

```
python -m sample_factory.huggingface.load_from_hub -r <HuggingFace_repo_id> -d <train_dir_path>
```

命令行参数是：

- `-r`：要下载的 HF 存储库的存储库 ID。存储库 ID 的格式应为 `<username>/<repo_name>`
- `-d`：可选参数，用于指定保存实验的目录。默认为 `./train_dir` ，这会将存储库保存到 `./train_dir/<repo_name>`

### 直接下载模型库

Hugging Face 存储库可以直接使用 `git clone` 下载：

```
git clone git@hf.co:<Name of HuggingFace Repo> # example: git clone git@hf.co:bigscience/bloom
```

## 将下载的模型与 Sample-Factory 一起使用

下载模型后，您可以使用与您的环境相对应的enjoy脚本来运行存储库中的模型。例如，如果您正在下载 `mujoco-ant` 模型，则可以使用以下命令运行它：

```
python -m sf_examples.mujoco.enjoy_mujoco --algo=APPO --env=mujoco_ant --experiment=<repo_name> --train_dir=./train_dir
```

请注意，如果您本地的 train_dir 的路径与 `cfg.json` 中的路径不同，您可能需要指定 `--train_dir`

## 分享你的模型
### 使用push_to_hub

如果您想上传而不生成评估指标或重播视频，可以使用 `push_to_hub` 脚本：

```
python -m sample_factory.huggingface.push_to_hub -r <hf_username>/<hf_repo_name> -d <experiment_dir_path>
```

命令行参数是：- `-r`：保存在 HF Hub 上的 repo_id。这与享受脚本中的`hf_repository`相同，并且必须采用`<hf_username>/<hf_repo_name>`的形式
- `-d`：要上传的实验目录的完整路径

### 使用enjoy.py

您可以使用环境的 `enjoy` 脚本和 `--push_to_hub` 标志将模型上传到 Hub。使用`enjoy`上传还可以生成评估指标和重播视频。

评估指标是通过在指定环境中运行模型多次并报告这些运行的平均值和标准奖励来生成的。

其他相关的命令行参数是：

- `--hf_repository`：要推送到的存储库。格式必须为`<username>/<repo_name>`。模型将保存到`https://huggingface.co/<username>/<repo_name>`
- `--max_num_episodes`：上传前要评估的集数。用于生成评估指标。建议使用多个片段来生成准确的平均值和标准差。
- `--max_num_frames`：上传前评估的帧数。 `max_num_episodes` 的替代品
- `--no_render`：禁用渲染和显示环境步骤的标志。建议设置此标志以加快评估过程。

您还可以在评估期间保存模型的视频，以使用 `--save_video` 标志上传到中心- `--video_frames`：视频中要渲染的帧数。默认为 -1，渲染整个剧集
- `--video_name`：要另存为的视频的名称。如果`None`，将保存到实验目录中的`replay.mp4`

例如：

```
python -m sf_examples.mujoco_examples.enjoy_mujoco --algo=APPO --env=mujoco_ant --experiment=<repo_name> --train_dir=./train_dir --max_num_episodes=10 --push_to_hub --hf_username=<username> --hf_repository=<hf_repo_name> --save_video --no_render
```

### 句子变形金刚
https://huggingface.co/docs/hub/sentence-transformers.md