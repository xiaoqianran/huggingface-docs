<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 使用 TensorBoard

TensorBoard 提供了用于跟踪和可视化指标以及可视化模型的工具。所有包含 TensorBoard 跟踪的存储库都有一个带有托管 TensorBoard 实例的自动选项卡，任何人都可以轻松查看它，而无需任何额外的努力！

## 在 Hub 上探索 TensorBoard 模型

Hub 上有超过 52k 的存储库有 TensorBoard 痕迹。您可以通过[models page](https://huggingface.co/models?filter=tensorboard)左侧的过滤找到它们。例如，如果您转到 [aubmindlab/bert-base-arabertv02](https://huggingface.co/aubmindlab/bert-base-arabertv02) 存储库，则会有一个 **Metrics** 选项卡。如果选择它，您将查看 TensorBoard 实例。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/libraries-tensorflow.png)

## 添加您的 TensorBoard 轨迹

Hub 自动检测 TensorBoard 痕迹（例如 `tfevents`）。将 TensorBoard 文件推送到 Hub 后，它们将自动启动一个实例。

## 其他资源

* TensorBoard [documentation](https://www.tensorflow.org/tensorboard)。

### 蒂姆
https://huggingface.co/docs/hub/timm.md