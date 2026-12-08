# Adapt and Export Models

## Input Channels

Set `in_chans` to the number of channels your model will receive. For a non-RGB
checkpoint, its pretrained configuration's `input_size[0]` must describe the
**source checkpoint's** channel count. For example, to use two stacked 13-band
images with a matching 13-band ResNet-18 checkpoint:

```py
import timm

model = timm.create_model(
    'resnet18',
    pretrained=True,
    in_chans=26,
    num_classes=10,
    pretrained_cfg_overlay={
        'file': 'path/to/your_13_band_resnet18.pth',
        'input_size': (13, 224, 224),
        'num_classes': 10,
    },
)
```

This example requires your own checkpoint with the matching architecture and
source class count. Input convolution weights are repeated or truncated in
channel order, then multiplied by the source-to-target channel ratio. Thus a
13-to-26 conversion repeats the weights twice and scales them by 1/2; repeated
copies of the same frame preserve the input convolution's response. A 13-to-11
conversion keeps the first 11 channels and scales by 13/11. Matching channel
counts load unchanged. Conversion to one channel sums the source-channel weights.

For direct weight conversion, specify the same source information explicitly:

```py
from timm.models import adapt_input_conv

temporal_weights = adapt_input_conv(26, pretrained_weights, base_chans=13)
```

`base_chans` describes physical image channels, which can differ from a
space-to-depth stem's convolution input dimension. The existing RGB default and
space-to-depth grayscale conversion remain supported; other space-to-depth
channel conversions still use the unsupported-format fallback during loading.
Band-specific selection, semantic band matching, and normalization are not
inferred: arrange the bands and preprocessing for your sensor and task.

## Save Adapted Models

`model.pretrained_cfg` continues to describe the source checkpoint after adaptation.
The current model exposes `in_chans` and `num_classes`. An instance-owned `_traits`
dictionary records its nominal `img_size`, `fixed_input_size` constraint, and
`first_conv` path. The separate `_model_args` dictionary records construction
arguments for export. Supported `set_input_size()` methods update the traits and
reconstruction arguments together.

Use `timm.models.get_model_traits(model)` to inspect a copy of the traits plus the
current `in_chans` and `num_classes` attributes. Those counts are read from the
attributes instead of duplicated in `_traits`, so classifier resets stay reflected.
`timm.models.get_model_input_config(model)` resolves the input configuration from
these traits, and `timm.models.get_model_args(model)` returns reconstruction arguments.

Hub export writes a new configuration describing the saved weights without changing
the live source configuration. Pass the preprocessing used for the adapted model:

```py
from timm.models import save_for_hf

save_for_hf(model, 'my_model', data_config=data_config)
restored = timm.create_model('local-dir:my_model', pretrained=True)
```

The built-in training, validation, inference, and benchmark scripts resolve input
settings against the current model. The existing `resolve_data_config` and
`resolve_model_data_config` helpers retain their source-config behavior.

## Exported Construction Arguments

The factory records construction arguments such as activation, normalization, and
embedding dimensions. Export excludes device/dtype placement and captured training
regularization: `drop_rate`, `drop_path_rate`, `drop_block_rate`, and `*_drop_rate`.
Reloading therefore uses the architecture's regularization defaults unless the
caller supplies new values. Explicit export `model_args` can retain a rate when
that is intentional.

Callable arguments cannot be serialized reliably. Prefer registered string names
when constructing a model, or supply an equivalent name when exporting:

```py
import torch.nn as nn

model = timm.create_model('resnet18', act_layer=nn.SiLU)
save_for_hf(model, 'my_silu_resnet', model_args={'act_layer': 'silu'})
```

Without a serializable replacement, export raises an error naming the argument.
Dropping it silently could reconstruct a different model even when its weights
load successfully.

### Using Pretrained Models as Feature Extractors
https://huggingface.co/docs/timm/v1.0.32/feature_extraction.md

# Feature Extraction

All of the models in `timm` have consistent mechanisms for obtaining various types of features from the model for tasks besides classification.

## Penultimate Layer Features (Pre-Classifier Features)

The features from the penultimate model layer can be obtained in several ways without requiring model surgery (although feel free to do surgery). One must first decide if they want pooled or un-pooled features.

### Unpooled

There are three ways to obtain unpooled features. The final, unpooled features are sometimes referred to as the last hidden state. In `timm` this is up to and including the final normalization layer (in e.g. ViT style models) but does not include pooling / class token selection and final post-pooling layers.

Without modifying the network, one can call `model.forward_features(input)` on any model instead of the usual `model(input)`. This will bypass the head classifier and global pooling for networks.

If one wants to explicitly modify the network to return unpooled features, they can either create the model without a classifier and pooling, or remove it later. Both paths remove the parameters associated with the classifier from the network.

#### forward_features()

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('xception41', pretrained=True)
>>> o = m(torch.randn(2, 3, 299, 299))
>>> print(f'Original shape: {o.shape}')
>>> o = m.forward_features(torch.randn(2, 3, 299, 299))
>>> print(f'Unpooled shape: {o.shape}')
```

Output:

```text
Original shape: torch.Size([2, 1000])
Unpooled shape: torch.Size([2, 2048, 10, 10])
```

#### Create with no classifier and pooling

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('resnet50', pretrained=True, num_classes=0, global_pool='')
>>> o = m(torch.randn(2, 3, 224, 224))
>>> print(f'Unpooled shape: {o.shape}')
```

Output:

```text
Unpooled shape: torch.Size([2, 2048, 7, 7])
```

#### Remove it later

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('densenet121', pretrained=True)
>>> o = m(torch.randn(2, 3, 224, 224))
>>> print(f'Original shape: {o.shape}')
>>> m.reset_classifier(0, '')
>>> o = m(torch.randn(2, 3, 224, 224))
>>> print(f'Unpooled shape: {o.shape}')
```

Output:

```text
Original shape: torch.Size([2, 1000])
Unpooled shape: torch.Size([2, 1024, 7, 7])
```

#### Chaining unpooled output to classifier

The last hidden state can be fed back into the head of the model using the `forward_head()` function.

```py
>>> model = timm.create_model('vit_medium_patch16_reg1_gap_256', pretrained=True)
>>> output = model.forward_features(torch.randn(2,3,256,256))
>>> print('Unpooled output shape:', output.shape)
>>> classified = model.forward_head(output)
>>> print('Classification output shape:', classified.shape)
```

Output:

```text
Unpooled output shape: torch.Size([2, 257, 512])
Classification output shape: torch.Size([2, 1000])
```

### Pooled

To modify the network to return pooled features, one can use `forward_features()` and pool/flatten the result themselves, or modify the network like above but keep pooling intact. 

#### Create with no classifier

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('resnet50', pretrained=True, num_classes=0)
>>> o = m(torch.randn(2, 3, 224, 224))
>>> print(f'Pooled shape: {o.shape}')
```

Output:

```text
Pooled shape: torch.Size([2, 2048])
```

#### Remove it later

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('ese_vovnet19b_dw', pretrained=True)
>>> o = m(torch.randn(2, 3, 224, 224))
>>> print(f'Original shape: {o.shape}')
>>> m.reset_classifier(0)
>>> o = m(torch.randn(2, 3, 224, 224))
>>> print(f'Pooled shape: {o.shape}')
```

Output:

```text
Original shape: torch.Size([2, 1000])
Pooled shape: torch.Size([2, 1024])
```

## Multi-scale Feature Maps (Feature Pyramid)

Object detection, segmentation, keypoint, and a variety of dense pixel tasks require access to feature maps from the backbone network at multiple scales. This is often done by modifying the original classification network. Since each network varies quite a bit in structure, it's not uncommon to see only a few backbones supported in any given obj detection or segmentation library.

`timm` allows a consistent interface for creating any of the included models as feature backbones that output feature maps for selected levels. 

A feature backbone can be created by adding the argument `features_only=True` to any `create_model` call. By default most models with a feature hierarchy will output up to 5 features up to a reduction of 32. However this varies per model, some models have fewer hierarchy levels, and some (like ViT) have a larger number of non-hierarchical feature maps and they default to outputting the last 3. The `out_indices` arg can be passed to `create_model` to specify which features you want.

### Create a feature map extraction model

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('resnest26d', features_only=True, pretrained=True)
>>> o = m(torch.randn(2, 3, 224, 224))
>>> for x in o:
...     print(x.shape)
```

Output:

```text
torch.Size([2, 64, 112, 112])
torch.Size([2, 256, 56, 56])
torch.Size([2, 512, 28, 28])
torch.Size([2, 1024, 14, 14])
torch.Size([2, 2048, 7, 7])
```

### Query the feature information

After a feature backbone has been created, it can be queried to provide channel or resolution reduction information to the downstream heads without requiring static config or hardcoded constants. The `.feature_info` attribute is a class encapsulating the information about the feature extraction points.

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('regnety_032', features_only=True, pretrained=True)
>>> print(f'Feature channels: {m.feature_info.channels()}')
>>> o = m(torch.randn(2, 3, 224, 224))
>>> for x in o:
...     print(x.shape)
```

Output:

```text
Feature channels: [32, 72, 216, 576, 1512]
torch.Size([2, 32, 112, 112])
torch.Size([2, 72, 56, 56])
torch.Size([2, 216, 28, 28])
torch.Size([2, 576, 14, 14])
torch.Size([2, 1512, 7, 7])
```

### Select specific feature levels or limit the stride

There are two additional creation arguments impacting the output features. 

* `out_indices` selects which indices to output
* `output_stride` limits the feature output stride of the network (also works in classification mode BTW)

#### Output index selection

The `out_indices` argument is supported by all models, but not all models have the same index to feature stride mapping. Look at the code or check feature_info to compare. The out indices generally correspond to the `C(i+1)th` feature level (a `2^(i+1)` reduction). For most convnet models, index 0 is the stride 2 features, and index 4 is stride 32. For many ViT or ViT-Conv hybrids there may be many to all features maps of the same shape, or a combination of hierarchical and non-hierarchical feature maps. It is best to look at the `feature_info` attribute to see the number of features, their corresponding channel count and reduction level.

`out_indices` supports negative indexing, this makes it easy to get the last, penultimate, etc feature map. `out_indices=(-2,)` would return the penultimate feature map for any model.

#### Output stride (feature map dilation)

`output_stride` is achieved by converting layers to use dilated convolutions. Doing so is not always straightforward, some networks only support `output_stride=32`.

```py
>>> import torch
>>> import timm
>>> m = timm.create_model('ecaresnet101d', features_only=True, output_stride=8, out_indices=(2, 4), pretrained=True)
>>> print(f'Feature channels: {m.feature_info.channels()}')
>>> print(f'Feature reduction: {m.feature_info.reduction()}')
>>> o = m(torch.randn(2, 3, 320, 320))
>>> for x in o:
...     print(x.shape)
```

Output:

```text
Feature channels: [512, 2048]
Feature reduction: [8, 8]
torch.Size([2, 512, 40, 40])
torch.Size([2, 2048, 40, 40])
```

## Flexible intermediate feature map extraction

In addition to using `features_only` with the model factory, all models support a `forward_intermediates()` method which provides a flexible mechanism for extracting both the intermediate feature maps and the last hidden state (which can be chained to the head). Additionally this method supports some model specific features such as returning class or distill prefix tokens for some models.

Accompanying the `forward_intermediates` function is a `prune_intermediate_layers` function that allows one to prune layers from the model, including both the head, final norm, and/or trailing blocks/stages that are not needed. 

An `indices` argument is used for both `forward_intermediates()` and `prune_intermediate_layers()` to select the features to return or layers to remove. As with the `out_indices` for `features_only` API, `indices` is model specific and selects which intermediates are returned.

In non-hierarchical block based models such as ViT the indices correspond to the blocks, in models with hierarchical stages they usually correspond to the output of the stem + each hierarchical stage. Both positive (from the start), and negative (relative to the end) indexing works, and `None` is used to return all intermediates.

The `prune_intermediate_layers()` call returns an indices variable, as negative indices must be converted to absolute (positive) indices when the model is trimmed.

```py
model = timm.create_model('vit_medium_patch16_reg1_gap_256', pretrained=True)
output, intermediates = model.forward_intermediates(torch.randn(2,3,256,256))
for i, o in enumerate(intermediates):
    print(f'Feat index: {i}, shape: {o.shape}')
```

```text
Feat index: 0, shape: torch.Size([2, 512, 16, 16])
Feat index: 1, shape: torch.Size([2, 512, 16, 16])
Feat index: 2, shape: torch.Size([2, 512, 16, 16])
Feat index: 3, shape: torch.Size([2, 512, 16, 16])
Feat index: 4, shape: torch.Size([2, 512, 16, 16])
Feat index: 5, shape: torch.Size([2, 512, 16, 16])
Feat index: 6, shape: torch.Size([2, 512, 16, 16])
Feat index: 7, shape: torch.Size([2, 512, 16, 16])
Feat index: 8, shape: torch.Size([2, 512, 16, 16])
Feat index: 9, shape: torch.Size([2, 512, 16, 16])
Feat index: 10, shape: torch.Size([2, 512, 16, 16])
Feat index: 11, shape: torch.Size([2, 512, 16, 16])
```

```py
model = timm.create_model('vit_medium_patch16_reg1_gap_256', pretrained=True)
print('Original params:', sum([p.numel() for p in model.parameters()]))

indices = model.prune_intermediate_layers(indices=(-2,), prune_head=True, prune_norm=True)  # prune head, norm, last block
print('Pruned params:', sum([p.numel() for p in model.parameters()]))

intermediates = model.forward_intermediates(torch.randn(2,3,256,256), indices=indices, intermediates_only=True)  # return penultimate intermediate
for o in intermediates:    
    print(f'Feat shape: {o.shape}')
```

```text
Original params: 38880232
Pruned params: 35212800
Feat shape: torch.Size([2, 512, 16, 16])
```

### Hyper-Parameters (HParams)
https://huggingface.co/docs/timm/v1.0.32/hparams.md

# HParams

Over the years, many `timm` models have been trained with various hyper-parameters as the libraries and models evolved. I don't have a record of every instance, but have recorded instances of many that can serve as a very good starting point.

Start with the [config file gists](#config-file-gists) for recorded runs, or the
[selected recipes](#selected-recipes) below for configs you can copy into a YAML file.
The [training script examples](training_script#imagenet-training-recipes) show their command line equivalents.

## Tags

Most `timm` trained models have an identifier in their pretrained tag that relates them (roughly) to a family / version of hparams I've used over the years.

The recipe family is a hint, not a complete configuration. Match the full checkpoint name, training dataset, and
resolution when choosing a config. For example, `vit_medium_patch16_reg4_gap_256.sbb_in1k` was trained on ImageNet-1k,
while `.sbb_in12k_ft_in1k` identifies ImageNet-12k pretraining followed by ImageNet-1k fine-tuning.
Some tags encode a schedule and resolution instead of a family name: MobileNetV4's `e500_r256_in1k` belongs to the
`ra4` family even though `ra4` is absent from the tag.

| Tag(s) | Description | Optimizer | LR Schedule | Other Notes |
|--------|-------------|-----------|-------------|-------------|
| `a1h` | Based on [ResNet Strikes Back](https://arxiv.org/abs/2110.00476) `A1` recipe | LAMB | Cosine with warmup | Stronger dropout, stochastic depth, and RandAugment than paper `A1` recipe |
| `ah` | Based on [ResNet Strikes Back](https://arxiv.org/abs/2110.00476) `A1` recipe | LAMB | Cosine with warmup | No CutMix. Stronger dropout, stochastic depth, and RandAugment than paper `A1` recipe |
| `a1`, `a2`, `a3` | ResNet Strikes Back `A{1,2,3}` recipe | LAMB with BCE loss | Cosine with warmup | — |
| `b1`, `b2`, `b1k`, `b2k` | Based on [ResNet Strikes Back](https://arxiv.org/abs/2110.00476) `B` recipe (equivalent to `timm` `RA2` recipes) | RMSProp (TF 1.0 behaviour) | Step (exponential decay w/ staircase) with warmup | — |
| `c`, `c1`, `c2`, `c3` | Based on [ResNet Strikes Back](https://arxiv.org/abs/2110.00476) `C` recipes | SGD (Nesterov) with AGC | Cosine with warmup | — |
| `ch` | Based on [ResNet Strikes Back](https://arxiv.org/abs/2110.00476) `C` recipes | SGD (Nesterov) with AGC | Cosine with warmup | Stronger dropout, stochastic depth, and RandAugment than paper `C1`/`C2` recipes |
| `d`, `d1`, `d2` | Based on [ResNet Strikes Back](https://arxiv.org/abs/2110.00476) `D` recipe | AdamW with BCE loss | Cosine with warmup | — |
| `sw` | DeiT / Swin-style train/pretrain recipes, also used for ConvNeXt and hybrid models | AdamW, often with gradient clipping | Cosine with warmup | EMA varies by run |
| `sbb` | [Searching for Better ViT Baselines](https://huggingface.co/blog/rwightman/vit-sbb-imagenet-full) | AdamW or NAdamW | Cosine with warmup | Repeated augmentation; layer decay for fine-tuning |
| `ra`, `ra2`, `ra3`, `racm`, `raa` | RandAugment recipes. Inspired by EfficientNet RandAugment recipes. Covered by `B` recipe in [ResNet Strikes Back](https://arxiv.org/abs/2110.00476). | RMSProp (TF 1.0 behaviour), EMA | Step (exponential decay w/ staircase) with warmup | — |
| `ra4` | RandAugment v4. Inspired by MobileNetV4 hparams. | AdamW or NAdamW, EMA | Cosine with warmup | Includes long-schedule ResNet recipes; optimizer betas vary by model |
| `am` | AugMix recipe | SGD (Nesterov) with JSD loss | Cosine with warmup | — |
| `ram` | AugMix (with RandAugment) recipe | SGD (Nesterov) with JSD loss | Cosine with warmup | — |
| `bt` | Bag-of-Tricks recipe | SGD (Nesterov) | Cosine with warmup | — |

## Config File Gists

These collections contain the recorded YAML configs, including settings specific to the original machines and
training script version. Open a gist, choose a model's YAML file, and use **Raw** to save it locally.

| Gist collection | Recipe family | Contents and original setup |
|-----------------|---------------|-----------------------------|
| [MobileNetV4 and long-schedule ResNets](https://gist.github.com/rwightman/f6705cb65c03daeebca8aa129b1b94ad) | `ra4` | Conv and hybrid MobileNetV4 runs; GPU counts are in filenames. Also includes 3600-epoch ResNet configs. |
| [Searching for Better ViT Baselines](https://gist.github.com/rwightman/fb37c339efd2334177ff99a8083ebbc4) | `sbb` | ImageNet-1k training, ImageNet-12k pretraining, and fine-tuning; 2 or 4 GPUs as named in each file. |
| [ConvNeXt training and fine-tuning](https://gist.github.com/rwightman/ee0b02c1e99a0761264d1d1319e95e5b) | ConvNeXt recipes | Atto/Nano training on 4 GPUs; Tiny/Small ImageNet-12k to ImageNet-1k fine-tuning on 8 GPUs. |
| [ViT, ConvNeXt, CoAtNet, and MaxViT](https://gist.github.com/rwightman/943c0fe59293b44024bbd2d5d23e6303) | DeiT / Swin-style | Mixed training and fine-tuning configs; 4–8 GPU or TPU devices. Many use TFDS. |
| [ResNet-D and ECA-ResNet RA2](https://gist.github.com/rwightman/07839a82d0f50e42840168bc43df70b3) | `ra2` | ResNet-18D/34D/50D and ECA-ResNet-26D; 2 GPUs, explicit learning rates. |
| [RegNet and RegNetZ](https://gist.github.com/rwightman/37252f8d7d850a94e43f1fcb7b3b8322) | `ra3`, SGD + AGC | 8 TPU cores. Some files are templates with `model: xxx`; the README notes a recipe/checkpoint mismatch for RegNetY-064. |
| [NFNet with adaptive gradient clipping](https://gist.github.com/rwightman/e69d5f456047c16773a77182cea68c3c) | SGD + AGC | Historical ECA-NFNet-L1 config in `nfnet.yaml`; uses Apex `fusedsgd`. |
| [MLP models on TPU](https://gist.github.com/rwightman/d6c264a9001f9167e06c209f630b2cc6) | AdamW | Historical gMLP, gMixer, and ResMLP runs tied to the experimental `bits_and_tpu` branch. |
| [Tiny test models](https://gist.github.com/rwightman/9ba8efc39a546426e99055720d2f705f) | MobileNetV4-derived | Small test ViTs and ConvNeXts with 1600–1800 epoch schedules. |

### Adapting a recorded config

Pass a local file with `--config hparams.yaml`; command line arguments override its values. See
[config files](training_script#config-files) for details.

* Set `--data-dir` for your machine. For an ImageFolder dataset, also override a saved TFDS dataset with
  `--dataset imagefolder/`. Training expects class subfolders under `train/` and `validation/`
  (or choose the validation directory with `--val-split`).
* Check `model`, `pretrained`, `num_classes`, and any checkpoint paths. A fine-tuning config needs its original
  pretrained checkpoint; an architecture name alone may select different default weights today.
* Old files can contain removed options such as `apex_amp`, `native_amp`, `amp_impl`, or `force_cpu`.
  Current `train.py` warns about unknown keys. The inline configs below use current options.
  Old `fusedadamw` / `fusedsgd` optimizer names refer to Apex implementations; switching to `adamw` / `sgd`
  is an adaptation of that run.

For fixed-size training, effective global batch size is:

```text
batch_size × number of training processes × grad_accum_steps
```

`batch_size` is per process (normally one GPU). A nonzero `lr` is used directly and is **not** automatically
rescaled. With `lr` unset (`null` in YAML), `lr_base` is scaled relative to `lr_base_size`.
Set `lr_base_scale: sqrt` for the AdamW/NAdamW recipes below; linear scaling is commonly used for SGD/RMSProp.
Large batch-size changes still need tuning. Gradient accumulation preserves the effective batch size but does
not enlarge the batch seen by BatchNorm.

For cosine schedules, `warmup_prefix: true` adds warmup before the `epochs` schedule;
`cooldown_epochs` adds a final period at the minimum LR. Keep these settings when adapting an old run.

## Selected recipes

These examples retain the training settings from specific gist files and omit machine paths and unused options.
Model tags pin the preprocessing configuration; weights are loaded only when `pretrained: true`.
The reference accuracies below are evaluations of the published checkpoints from
[results-imagenet.csv](https://github.com/huggingface/pytorch-image-models/blob/main/results/results-imagenet.csv),
not measurements from rerunning these examples. Resolution and validation crop matter when comparing results.

| Published checkpoint | Training | Evaluation size / crop | ImageNet-1k top-1 |
|----------------------|----------|------------------------|------------------|
| [mobilenetv4_conv_medium.e500_r256_in1k](https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k) | ImageNet-1k, 256px | 256 / 0.95; 320 / 1.0 | 79.916%; 80.890% |
| [vit_medium_patch16_reg4_gap_256.sbb_in1k](https://huggingface.co/timm/vit_medium_patch16_reg4_gap_256.sbb_in1k) | ImageNet-1k, 256px | 256 / 0.95 | 83.466% |
| [convnext_tiny.in12k_ft_in1k](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k) | ImageNet-12k → ImageNet-1k, 224px | 224 / 0.95; 288 / 1.0 | 84.192%; 84.448% |

### MobileNetV4 Conv Medium

Source: [mnv4_cm_r256_e500_gpu2.yaml](https://gist.github.com/rwightman/f6705cb65c03daeebca8aa129b1b94ad#file-mnv4_cm_r256_e500_gpu2-yaml).
The original run used 2 GPUs × 512 images = 1024 global batch, with a fixed LR of 0.002.
The schedule is 20 warmup epochs followed by 500 cosine epochs (520 total). Save as `mobilenetv4.yaml`:

```yaml
model: mobilenetv4_conv_medium.e500_r256_in1k
pretrained: false
img_size: 256
crop_pct: 0.95
batch_size: 512
opt: adamw
lr: 0.002
weight_decay: 0.1
clip_grad: 5.0
sched: cosine
sched_on_updates: true
epochs: 500
warmup_epochs: 20
warmup_prefix: true
warmup_lr: 0.0
min_lr: 0.0
cooldown_epochs: 0
aa: rand-m8-inc1-mstd1.0
mixup: 0.2
mixup_prob: 0.8
smoothing: 0.1
reprob: 0.25
remode: pixel
drop: 0.2
drop_path: 0.1
model_ema: true
model_ema_decay: 0.9998
model_ema_warmup: true
dist_bn: reduce
amp: true
amp_dtype: bfloat16
torchcompile: inductor
```

This example uses bfloat16 AMP as in the source run; use `--amp-dtype float16` on GPUs without bfloat16 support.
`torchcompile` can be omitted when compilation is not wanted.

### ViT Medium with registers

Source: [train-vit_medium_reg4-4gpu-in1k.yaml](https://gist.github.com/rwightman/fb37c339efd2334177ff99a8083ebbc4#file-train-vit_medium_reg4-4gpu-in1k-yaml),
also available as the checkpoint's [train_hparams.yaml](https://huggingface.co/timm/vit_medium_patch16_reg4_gap_256.sbb_in1k/blob/main/train_hparams.yaml).
This SBB run used 4 GPUs × 256 images = 1024 global batch. Square-root scaling gives
`0.0008 × sqrt(1024 / 512) ≈ 0.001131`. Its 600 epochs include warmup, with 10 cooldown epochs added.
Save as `vit-medium.yaml`:

```yaml
model: vit_medium_patch16_reg4_gap_256.sbb_in1k
pretrained: false
model_kwargs:
  fix_init: true
head_init_scale: 0.0
img_size: 256
crop_pct: 0.95
batch_size: 256
opt: adamw
opt_eps: 1.0e-8
lr: null
lr_base: 0.0008
lr_base_size: 512
lr_base_scale: sqrt
weight_decay: 0.07
clip_grad: 5.0
sched: cosine
sched_on_updates: true
epochs: 600
warmup_epochs: 20
warmup_prefix: false
warmup_lr: 5.0e-7
min_lr: 5.0e-7
cooldown_epochs: 10
aa: rand-m7-inc1-mstd1.0-n3
aug_repeats: 3
color_jitter: 0.0
mixup: 0.8
cutmix: 1.0
smoothing: 0.1
reprob: 0.2
remode: pixel
drop_path: 0.2
model_ema: false
seed: 0
amp: true
amp_dtype: float16
torchcompile: inductor
```

The initialization settings (`fix_init` and a zero-initialized classifier) are part of this recipe.
This particular run used AdamW and no EMA; other SBB files use NAdamW or different pretraining settings.

### ConvNeXt Tiny fine-tuning

Source: [hparams_84_00-convnext_tiny.in12k-args.yaml](https://gist.github.com/rwightman/ee0b02c1e99a0761264d1d1319e95e5b#file-hparams_84_00-convnext_tiny-in12k-args-yaml).
Start from [convnext_tiny.in12k](https://huggingface.co/timm/convnext_tiny.in12k), replace its classifier with
1000 classes, and fine-tune on ImageNet-1k. The original run used 8 GPUs × 512 images = 4096 global batch and
a fixed LR of 0.0001. It has 75 epochs including warmup, plus 10 cooldown epochs.
The source evaluates with a 1.0 crop; the checkpoint's benchmark results above use the stated evaluation crops.
Save as `convnext-tiny-ft.yaml`:

```yaml
model: convnext_tiny.in12k
pretrained: true
num_classes: 1000
img_size: 224
crop_pct: 1.0
batch_size: 512
grad_checkpointing: true
opt: adamw
lr: 0.0001
weight_decay: 0.05
layer_decay: 0.75
clip_grad: 3.0
sched: cosine
sched_on_updates: false
epochs: 75
warmup_epochs: 10
warmup_prefix: false
warmup_lr: 1.0e-6
min_lr: 5.0e-7
cooldown_epochs: 10
lr_noise: [0.1, 1.0]
aa: rand-m8-inc1-mstd101
mixup: 0.8
cutmix: 1.0
smoothing: 0.1
reprob: 0.3
remode: pixel
drop_path: 0.1
model_ema: true
model_ema_decay: 0.9998
amp: true
amp_dtype: float16
```

For example, launch the saved MobileNetV4 config with:

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --config mobilenetv4.yaml --data-dir /data/imagenet --experiment mobilenetv4-cm
```

Use 4 processes for `vit-medium.yaml` or 8 for `convnext-tiny-ft.yaml` to match the original global batch sizes,
or adjust batch size, accumulation, and LR for your hardware.

### Using The Official Training Script
https://huggingface.co/docs/timm/v1.0.32/training_script.md

# Scripts

A train, validation, inference, and checkpoint cleaning script included in the github root folder. Scripts are not currently packaged in the pip release.

The training and validation scripts evolved from early versions of the [PyTorch Imagenet Examples](https://github.com/pytorch/examples). I have added significant functionality over time, including CUDA specific performance enhancements based on
[NVIDIA's APEX Examples](https://github.com/NVIDIA/apex/tree/master/examples).

## Training Script

The variety of training args is large and not all combinations of options (or even options) have been fully tested. For the training dataset folder, specify the folder to the base that contains a `train` and `validation` folder.

For a single-node run, use `torchrun` with one process per GPU. For example, after saving the
[MobileNetV4 config](hparams#mobilenetv4-conv-medium) as `mobilenetv4.yaml`:

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --config mobilenetv4.yaml --data-dir /data/imagenet --experiment mobilenetv4-cm
```

`./distributed_train.sh 2 ...` is a convenience wrapper around `torchrun`.
For one GPU, use `python train.py ...` and adjust the batch size and learning rate as described in
[HParams](hparams#adapting-a-recorded-config).

> [!TIP]
> `--amp` uses PyTorch native mixed precision, with float16 by default. Use `--amp-dtype bfloat16` on supported
> hardware. The examples below use native PyTorch AMP and DDP; Apex is not required.

### Config files

Any training argument can be given in a YAML file via `--config`, keyed by the argument name with underscores (`--weight-decay` becomes `weight_decay`). Command line arguments override the file. Each run writes the full set of effective arguments to `args.yaml` in its output folder, and that file is itself a valid `--config`, so a run can be reproduced with `python train.py --config output/train/my-run/args.yaml --experiment my-run-2`. The file records `output`, `experiment` and `resume` too, so without a new experiment name the command writes into the original folder, and with `--resume auto` continues the original run rather than repeating it. Config keys are validated against the script's arguments: unknown keys warn, invalid choices or non-numeric values for numeric arguments error.

### Resuming and milestone checkpoints

Each run writes `last.pth.tar` (always the latest epoch, with model, optimizer, EMA and AMP scaler state), `model_best.pth.tar`, and a ranked history of `checkpoint-N.pth.tar` files limited by `--checkpoint-hist`.

* `--resume PATH` restores that state and continues the schedule from the checkpoint's epoch. This is the usual way to start a new experiment folder from an existing checkpoint.
* `--resume auto` resumes in place: with `--output` and `--experiment` set, it continues from `last.pth.tar` in that experiment folder if one exists and otherwise starts a fresh run. The same command can be re-run after an interruption. The checkpoint history, best metric tracking and `summary.csv` all carry on consistently, so `--checkpoint-hist` eviction and `model_best` stay correct across the restart.
* `--stop-epoch N` stops after `N` completed epochs without changing the schedule set by `--epochs`. The final epoch is always evaluated and checkpointed, so a run can be trained in segments.
* `--save-epochs N [N ...]` keeps immutable `milestone-N.pth.tar` snapshots (N is a completed epoch count) outside the ranked history. They are hardlinked from `last.pth.tar` where the filesystem allows so they cost no extra space, and an evaluation is forced at those epochs.

Together these make warmup-stable-decay (WSD) experiments easy to run by hand: train a stable trunk once, then branch independent cooldowns from its milestones with full optimizer state.

```bash
# stable trunk through 30 completed epochs, keeping milestones at 18, 24 and 30. The 1 epoch decay is never reached.
python train.py --config configs/vit.yaml --sched wsd --sched-on-updates --epochs 31 --decay-epochs 1 \
    --stop-epoch 30 --save-epochs 18 24 30 --output output/wsd --experiment stable --resume auto

# a 6 epoch 1-sqrt cooldown branched from epoch 24, i.e. a 30 epoch run that shares the first 24 epochs with the trunk
python train.py --config configs/vit.yaml --sched wsd --sched-on-updates --epochs 30 --decay-epochs 6 --lr-decay-fn 1-sqrt \
    --resume output/wsd/stable/milestone-24.pth.tar --output output/wsd --experiment decay-p24-d6
```

The decay occupies the last `--decay-epochs` of the schedule, so a cooldown of `D` epochs from `P` completed epochs is `--epochs P+D --decay-epochs D` (subtract `--warmup-epochs` from `--epochs` when `--warmup-prefix` is used). `sweep.py` below automates this.

## Hyperparameter Sweeps

`sweep.py` (PyTorch 2.5 or newer) plans and runs sweeps over any `train.py` arguments, optionally with WSD branching. It writes one complete `train.py --config` file per job plus a `plan.json` with the job dependency graph, then runs ready jobs on a pool of local GPUs. The plan stays fixed while workers run. Every job is an ordinary `train.py` invocation with its own experiment folder, and each generated `run.sh` can be run by hand or handed to another scheduler.

A quick sweep needs no spec file. Search axes come from `--sweep`, the base configuration from the trailing `train.py` arguments after `--`:

```bash
python sweep.py run --name lr-wd --sweep lr=1e-4,3e-4,1e-3 --sweep weight_decay=0.05,0.1 --gpus 0,1,2,3 \
    -- --model vit_small_patch16_224 --data-dir /data/imagenet --sched cosine --epochs 100 --amp
```

`--gpus` lists the GPUs to run on, as indices into `CUDA_VISIBLE_DEVICES` when it is set (in a Slurm allocation, for example).

A WSD sweep shares one stable trunk per hyperparameter combination across many cooldowns. For each learning rate below, the trunk runs to 30 epochs with milestones at 18, 24 and 30, and a 6 epoch cooldown is branched from each milestone, 4 trunks and 12 cooldowns in total instead of 12 full runs. Cooldowns start as soon as their milestone exists, while the trunk continues. Jobs needing more than one GPU are launched with `torchrun`:

```bash
python sweep.py run --name vit-wsd --sweep lr=1e-3,5e-4,2e-4,1e-4 \
    --wsd-points 18 24 30 --wsd-decay-epochs 6 --wsd-decay-fn 1-sqrt --gpus-per-job 2 --gpus 0,1 \
    -- --model vit_small_patch16_224 --data-dir /data/imagenet --warmup-epochs 3 --warmup-prefix --amp
```

The planner owns the following flags, so they can't be given on the command line or swept.

In every sweep:

* `--output`
* `--experiment`
* `--resume`
* `--stop-epoch`
* `--save-epochs`

Additionally, in a WSD sweep:

* `--sched` (it may be given as `wsd`, which the planner sets anyway)
* `--epochs`
* `--decay-epochs`
* `--lr-decay-fn`

A YAML spec adds random search with distributions, paired (zipped) axes, repeats over seeds and a base config file, see the docstring at the top of `sweep.py` for the schema. `python sweep.py plan spec.yaml` writes the configs and `graph.dot` without running anything.

The sweep lives in `output/sweeps/<name>/`, relative to the spec file (or the working directory for a command line sweep), with one folder per trial, named after the swept values (`trial-000-lr0.001`), each containing the job experiment folders. Every kept checkpoint is a full copy with optimizer state, so sweep jobs keep one ranked checkpoint besides `last.pth.tar` and `model_best.pth.tar` (`--checkpoint-hist 1`), and WSD sweeps step the schedule per update (`--sched-on-updates`). Setting either in the base configuration overrides it. While it runs, or afterwards:

```bash
python sweep.py status output/sweeps/vit-wsd    # job states and progress
python sweep.py results output/sweeps/vit-wsd   # ranked endpoint metrics, written to results.csv
```

Results compare trials at equal budgets. A WSD sweep shows one row per trial and one column per cooldown (`p24-d6` is a 6 epoch cooldown from 24 epochs) with the final metric, averaged over repeats, and the best of each column marked. A plain sweep is ranked by its final metric within each epoch budget. `results.csv` holds every job, trunk segments included, with the best epoch of each. Without a validation set the ranking falls back to the training loss, and the endpoint checkpoints can be evaluated with `validate.py`.

Running `sweep.py run` again on an interrupted sweep resumes it: finished jobs are skipped and a job with a partial run continues from its own `last.pth.tar`. Workers on several machines sharing the sweep folder can each run it. They coordinate through `flock` locks under `state/locks`, which every training process of a job holds as well, so a job whose worker died is neither started again nor replanned until its last process has exited. A sweep shared by several machines needs a filesystem whose `flock` works across all of them, such as NFSv4 or Lustre mounted with `-o flock`. Mounts with local-only locking don't coordinate across machines, so check locking from each client. Stopping a worker (Ctrl-C, or SIGTERM from `scancel`) stops its jobs, and running a job's `run.sh` by hand bypasses the coordination.

Lock files under `state/locks` are permanent: never delete or replace them to clear a busy sweep. Stop or wait for its workers and training processes instead. A `running (gone)` status means the training lock is free but the attempt has not been reconciled; run a worker to settle it and resume unfinished work. `status` and `results` do not repair job state.

A worker reads the plan once when it starts. To change a sweep, stop all of its workers and training processes, plan again with `--force`, then start them again. Before any job has started, anything about the plan can change. Afterwards its training jobs can only be extended: more trials, cooldowns, or WSD points after the existing ones, where each trunk continues from where it stopped. Changes to existing training jobs need a new sweep. The generated paths are fixed when the plan is written, so plan again under a new location rather than moving a sweep folder.

If planning is interrupted, workers detect configs or launchers from an incomplete plan write and refuse to start. Re-run the original planning command with `--force` to finish or repair the plan, then restart the workers. Each successful plan write publishes a matching generation in `plan.json`, the configs and the launchers; an unchanged, complete plan writes nothing.

For example, to extend the CLI WSD sweep above to 36 stable epochs, stop its workers and jobs, then repeat the original planning arguments with the later point appended:

```bash
python sweep.py plan --force --name vit-wsd --sweep lr=1e-3,5e-4,2e-4,1e-4 \
    --wsd-points 18 24 30 36 --wsd-decay-epochs 6 --wsd-decay-fn 1-sqrt --gpus-per-job 2 \
    -- --model vit_small_patch16_224 --data-dir /data/imagenet --warmup-epochs 3 --warmup-prefix --amp
python sweep.py run output/sweeps/vit-wsd --gpus 0,1
```

For a YAML sweep, append the point in the original spec and run `python sweep.py plan spec.yaml --force` before restarting. Keep `wsd.decay_epochs` explicit and unchanged (`[6]` in this example): its default is 20% of the final point, so extending the horizon can otherwise change existing cooldowns. Preserve existing trial IDs; reordering or expanding grid axes can renumber trials. With `lr_noise`, the trunk's schedule depends on its horizon, so adding a later point to a started sweep requires a new sweep.

Training settings belong in the plan: use the spec's `train` block, or arguments after `--` when creating a CLI sweep. There are no runtime training overrides. Reporting settings, such as the ranking metric, and output settings (`checkpoint_hist`, `log_wandb`, `wandb_project`, `wandb_tags`) may be changed offline with `--force` without resetting job state or changing training identity. Output settings apply to future attempts; completed jobs are not rerun.

`sweep.py` requires Unix `flock`: tested on Linux, expected to work but untested on macOS. Native Windows is unsupported; use WSL2. Locks don't survive a network partition that outlasts an NFS lease: a disconnected process may keep training after losing its locks, so another machine can start an overlapping attempt.

## Validation / Inference Scripts

Validation and inference scripts are similar in usage. One outputs metrics on a validation set and the other outputs topk class ids in a csv. Specify the folder containing validation images, not the base as in training script. 

To validate with the model's pretrained weights (if they exist):

```bash
python validate.py --data-dir /imagenet/validation/ --model seresnext26_32x4d --pretrained
```

To run inference from a checkpoint:

```bash
python inference.py --data-dir /imagenet/validation/ --model mobilenetv3_large_100 --checkpoint ./output/train/model_best.pth.tar
```

## Training Examples

### ImageNet training recipes

These commands correspond to the [selected HParams recipes](hparams#selected-recipes), where you can find
copyable YAML configs, source gists, and published checkpoint results. They assume ImageFolder data under
`/data/imagenet/train/` and `/data/imagenet/validation/`. `--batch-size` is **per GPU**.
The explicit learning rates in the MobileNetV4 and ConvNeXt examples apply to the stated global batch sizes;
they do not scale automatically if the number of GPUs changes.

#### MobileNetV4 Conv Medium, ImageNet-1k

From [mnv4_cm_r256_e500_gpu2.yaml](https://gist.github.com/rwightman/f6705cb65c03daeebca8aa129b1b94ad#file-mnv4_cm_r256_e500_gpu2-yaml):
2 GPUs, global batch 1024, 256px training, and 20 warmup + 500 cosine epochs.
The corresponding weights are [mobilenetv4_conv_medium.e500_r256_in1k](https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k).

```bash
torchrun --standalone --nproc_per_node=2 train.py --data-dir /data/imagenet \
  --model mobilenetv4_conv_medium.e500_r256_in1k --img-size 256 --crop-pct 0.95 --batch-size 512 \
  --opt adamw --lr 0.002 --weight-decay 0.1 --clip-grad 5.0 \
  --sched cosine --sched-on-updates --epochs 500 --warmup-epochs 20 --warmup-prefix \
  --warmup-lr 0 --min-lr 0 --cooldown-epochs 0 \
  --aa rand-m8-inc1-mstd1.0 --mixup 0.2 --mixup-prob 0.8 --smoothing 0.1 \
  --reprob 0.25 --remode pixel --drop 0.2 --drop-path 0.1 \
  --model-ema --model-ema-decay 0.9998 --model-ema-warmup --dist-bn reduce \
  --amp --amp-dtype bfloat16 --torchcompile inductor --experiment mobilenetv4-cm
```

Use `--amp-dtype float16` if your GPU does not support bfloat16; `--torchcompile inductor` is optional.

#### ViT Medium with registers, ImageNet-1k

From [train-vit_medium_reg4-4gpu-in1k.yaml](https://gist.github.com/rwightman/fb37c339efd2334177ff99a8083ebbc4#file-train-vit_medium_reg4-4gpu-in1k-yaml):
4 GPUs, global batch 1024, and 600 epochs including warmup + 10 cooldown epochs.
The corresponding weights are [vit_medium_patch16_reg4_gap_256.sbb_in1k](https://huggingface.co/timm/vit_medium_patch16_reg4_gap_256.sbb_in1k).

```bash
torchrun --standalone --nproc_per_node=4 train.py --data-dir /data/imagenet \
  --model vit_medium_patch16_reg4_gap_256.sbb_in1k --model-kwargs fix_init=True --head-init-scale 0 \
  --img-size 256 --crop-pct 0.95 --batch-size 256 \
  --opt adamw --opt-eps 1e-8 --lr-base 0.0008 --lr-base-size 512 --lr-base-scale sqrt \
  --weight-decay 0.07 --clip-grad 5.0 --sched cosine --sched-on-updates \
  --epochs 600 --warmup-epochs 20 --warmup-lr 5e-7 --min-lr 5e-7 --cooldown-epochs 10 \
  --aa rand-m7-inc1-mstd1.0-n3 --aug-repeats 3 --color-jitter 0 \
  --mixup 0.8 --cutmix 1.0 --smoothing 0.1 --reprob 0.2 --remode pixel --drop-path 0.2 \
  --seed 0 --amp --amp-dtype float16 --torchcompile inductor --experiment vit-medium-sbb
```

This run uses AdamW without EMA. Its peak LR is approximately 0.001131 at global batch 1024.

#### ConvNeXt Tiny, ImageNet-12k to ImageNet-1k fine-tuning

From [hparams_84_00-convnext_tiny.in12k-args.yaml](https://gist.github.com/rwightman/ee0b02c1e99a0761264d1d1319e95e5b#file-hparams_84_00-convnext_tiny-in12k-args-yaml):
8 GPUs, global batch 4096, and 75 epochs including warmup + 10 cooldown epochs.
Load the **ImageNet-12k** weights and set `--num-classes 1000` to replace the classifier for fine-tuning.
The resulting checkpoint family is [convnext_tiny.in12k_ft_in1k](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k).

```bash
torchrun --standalone --nproc_per_node=8 train.py --data-dir /data/imagenet \
  --model convnext_tiny.in12k --pretrained --num-classes 1000 \
  --img-size 224 --crop-pct 1.0 --batch-size 512 --grad-checkpointing \
  --opt adamw --lr 1e-4 --weight-decay 0.05 --layer-decay 0.75 --clip-grad 3.0 \
  --sched cosine --epochs 75 --warmup-epochs 10 --warmup-lr 1e-6 --min-lr 5e-7 \
  --cooldown-epochs 10 --lr-noise 0.1 1.0 \
  --aa rand-m8-inc1-mstd101 --mixup 0.8 --cutmix 1.0 --smoothing 0.1 \
  --reprob 0.3 --remode pixel --drop-path 0.1 --model-ema --model-ema-decay 0.9998 \
  --amp --amp-dtype float16 --experiment convnext-tiny-ft
```

### Multi-label classification

Use `--task multilabel` for images with multiple independent labels.

* **`--num-classes`** sets the vocabulary size.
* **`--target-format indices`** (default) reads the target column as a list of positive, zero-based class IDs.
  Labels are converted to float multi-hot targets before batching, and empty lists represent images with no
  positive labels.
* **`--target-format multihot`** reads a dense multi-hot vector of length `--num-classes` (bool, int, or float values
  in `[0, 1]`). The vector is used as-is, so soft values train directly with BCE and are binarized at 0.5 for the
  evaluation metrics. Class maps for multi-hot targets must be keyed by source class index.

Without the flag every list is read as class indices, since an integer multi-hot vector is indistinguishable from an
index list.

The [plant pathology dataset](https://huggingface.co/datasets/timm/plant-pathology-2021) provides this format: an `image` column and a `labels` column containing a sequence of `ClassLabel` values. Its six classes are `complex`, `frog_eye_leaf_spot`, `healthy`, `powdery_mildew`, `rust`, and `scab`. For example, `[5, 1, 0]` becomes `[1, 1, 0, 0, 0, 1]`.

```bash
python train.py --dataset hfds/timm/plant-pathology-2021 \
  --task multilabel --target-key labels --num-classes 6 \
  --model resnet50 --pretrained --batch-size 32 --epochs 30 \
  --opt adamw --lr 1e-4 --weight-decay 0.01 --amp

python validate.py --dataset hfds/timm/plant-pathology-2021 \
  --task multilabel --target-key labels --num-classes 6 \
  --model resnet50 --checkpoint ./output/train/<experiment>/model_best.pth.tar
```

`hfids/timm/plant-pathology-2021` supports streaming with the same target format. Reader support:

* **Hugging Face `hfds` and `hfids`** support multi-label targets.
* **WebDataset (`wds`)** supports lists of class IDs stored in each sample's `.json` sidecar under the field named
  by `--target-key`. Without `--target-key`, the `.cls` file supplies a single class index.
* **Folder and tar readers** yield single class indices.

Datasets that store one binary field per label, such as
[Wake Vision](https://www.tensorflow.org/datasets/catalog/wake_vision), use these settings:

* **`--target-key person,depiction,body_part`** selects a comma separated list of fields. Each field becomes one class
  in the order listed, and values greater than zero count as positive. This works for the `hfds`, `hfids`, and `tfds`
  readers, and for WebDataset when the fields are in the `.json` sidecar.
* **`--num-classes`** must equal the number of fields.
* **`--target-format`** stays at its default, since multi-field keys define their own format.
* **Nested field paths** use `/`, for example `--input-key input --target-key output/pollen_output,output/wasps_output`
  for the TFDS `bee_dataset`. Single target keys accept the same paths. A literal field name containing `/`
  (such as TFDS `image/filename`) takes precedence over a path.

Standard and NaFlex loaders support multi-label targets, including mixup and cutmix; NaFlex training currently
requires a map-style dataset such as `hfds`.

The task trains with binary cross-entropy with logits. Smoothing defaults to zero for multi-label training; setting `--smoothing s` moves each binary target to `target * (1 - s) + 0.5 * s`, applied by Mixup/CutMix when they are active and by the loss otherwise. Existing `--bce-sum` and `--bce-target-thresh` options also apply. Distillation and JSD loss are not supported by this task.

`--loss` selects other losses (`bce` is the multi-label default):

* `asl`: [Asymmetric Loss](https://arxiv.org/abs/2009.14119). It follows the same smoothing and Mixup/CutMix behavior as
  BCE and is computed in float32 so it is safe with `--amp`.

  * **`--asl-gamma-neg`** sets focusing for negative targets (default 4).
  * **`--asl-gamma-pos`** sets focusing for positive targets (default 1).
  * **`--asl-clip`** sets the probability margin for negatives (default 0.05).
  * **`--asl-reduction`** defaults to `batchmean`, summing the loss over classes and averaging over the batch.
    `sum` restores the original ASL reduction, which also sums over the batch so the effective learning rate scales
    with batch size.

* `twoway`: [Two-way Multi-Label Loss](https://staff.aist.go.jp/takumi.kobayashi/publication/2023/CVPR2023.pdf),
  contrasting positive and negative logits across the classes of each sample and the samples of each class.
  Its logits are ranking scores, so mAP is the meaningful metric; F1 at a sigmoid threshold is not calibrated.

  * **`--twoway-tp`** sets the positive logit temperature (default 4).
  * **`--twoway-tn`** sets the negative logit temperature (default 1).

* `zlpr`: [ZLPR](https://arxiv.org/abs/2208.02955), a hyperparameter-free multi-label extension of softmax cross-entropy with 0 as the built-in logit threshold.
* `db`: [Distribution-Balanced Loss](https://arxiv.org/abs/2007.09654) for long-tailed multi-label data. BCE with
  per-sample re-balancing weights that account for label co-occurrence, negative-tolerant regularization of the
  logits, and a focal term. It supports Mixup/CutMix and smoothing, with defaults from the reference DB configuration:

  * **`--db-neg-scale`** sets the negative logit scale (default 2).
  * **`--db-init-bias`** sets the class-prior logit shift factor (default 0.05).
  * **`--db-focal-gamma`** sets focal focusing (default 2).
  * **`--class-stats`** supplies the required training label counts as a class stats file (below).

`twoway` and `zlpr` need binary targets, so they do not support Mixup/CutMix or `--smoothing`.

For skewed label distributions, `bce` and `asl` support two weighting flags:

* **`--loss-pos-weight`** weights the positive term of each class, balancing positives against negatives within a
  class. This also shifts predictions towards positive (higher recall at a fixed threshold, less calibrated
  probabilities).
* **`--loss-class-weight`** weights the whole loss of each class, balancing the classes against each other and
  keeping calibration.

Each flag takes explicit weights (a single value, a comma separated list with one value per class, or a file) or a
method name that derives the weights from the training label counts given with `--class-stats`:

* `--loss-pos-weight neg_pos`: negatives / positives per class.
* `--loss-class-weight inv_freq`: inverse class frequency, normalized to a mean of 1.
* `--loss-class-weight effective_num`: [class-balanced](https://arxiv.org/abs/1901.05555) weights from the effective
  number of samples, normalized to a mean of 1.

Derived-weight options:

* **`--loss-weight-power`** sets the exponent for `neg_pos` and `inv_freq` (default 1), with 0.5 for a softer square
  root re-weighting.
* **`--loss-weight-beta`** sets beta for `effective_num` weights (default 0.999).
* **`--loss-weight-max`** caps the derived weights.

Both weighting flags can use the same stats. `class_weights.py` counts the labels of a split, with the same dataset
arguments as `train.py`, and writes the class stats file (`--method` previews the weights of a method):

```bash
python class_weights.py --dataset hfds/timm/plant-pathology-2021 --split train \
  --task multilabel --target-key labels --num-classes 6 --output stats.json

python train.py --dataset hfds/timm/plant-pathology-2021 \
  --task multilabel --target-key labels --num-classes 6 \
  --class-stats stats.json --loss-pos-weight neg_pos --loss-weight-power 0.5 ...
```

Deprecated flags:

| Old flag | Replacement |
|---|---|
| `--bce-loss` | `--loss bce` |
| `--jsd-loss` | `--loss jsd` |
| `--bce-pos-weight` | `--loss-pos-weight` |

Validation reports BCE loss, `map` (mean average precision), `micro_f1`, `macro_f1`, and `sample_f1`. Metrics are percentages and use the complete validation set, including predictions gathered across distributed ranks. Ordered distributed sampler padding is excluded. Exact mAP retains predictions on CPU until evaluation finishes, so its memory use scales with the number of examples and classes. Classes without positives contribute zero AP; F1 values with a zero denominator are zero.

`--eval-metric map` is the default for checkpoint selection and scheduling. F1 uses a sigmoid probability threshold of 0.5, configurable with `--multilabel-threshold`; mAP is independent of this threshold. Model outputs remain logits, so apply sigmoid for independent class probabilities when using the trained model.

### Historical ImageNet recipes

These earlier runs remain useful references for RMSProp, SGD, and AugMix/JSD training. Hardware and reported
metrics describe the original runs. For newer AdamW recipes, start with the examples above or the
[gist collections](hparams#config-file-gists).

#### EfficientNet-B2 with RandAugment - 80.4 top-1, 95.1 top-5

The original run used dual Titan RTX cards with NVIDIA Apex; current `--amp` uses native PyTorch AMP:

```bash
./distributed_train.sh 2 --data-dir /imagenet/ --model efficientnet_b2 -b 128 --sched step --epochs 450 --decay-epochs 2.4 --decay-rate .97 --opt rmsproptf --opt-eps .001 -j 8 --warmup-lr 1e-6 --weight-decay 1e-5 --drop 0.3 --drop-path 0.2 --model-ema --model-ema-decay 0.9999 --aa rand-m9-mstd0.5 --remode pixel --reprob 0.2 --amp --lr .016
```

#### MixNet-XL with RandAugment - 80.5 top-1, 94.9 top-5

The original run used dual Titan RTX cards with NVIDIA Apex; current `--amp` uses native PyTorch AMP:

```bash
./distributed_train.sh 2 --data-dir /imagenet/ --model mixnet_xl -b 128 --sched step --epochs 450 --decay-epochs 2.4 --decay-rate .969 --opt rmsproptf --opt-eps .001 -j 8 --warmup-lr 1e-6 --weight-decay 1e-5 --drop 0.3 --drop-path 0.2 --model-ema --model-ema-decay 0.9999 --aa rand-m9-mstd0.5 --remode pixel --reprob 0.3 --amp --lr .016 --dist-bn reduce
```

#### SE-ResNeXt-26-D and SE-ResNeXt-26-T

These hparams (or similar) work well for a wide range of ResNet architecture, generally a good idea to increase the epoch # as the model size increases... ie approx 180-200 for ResNe(X)t50, and 220+ for larger. Increase batch size and LR proportionally for better GPUs or with AMP enabled. These params were for 2 1080Ti cards:

```bash
./distributed_train.sh 2 --data-dir /imagenet/ --model seresnext26t_32x4d --lr 0.1 --warmup-epochs 5 --epochs 160 --weight-decay 1e-4 --sched cosine --reprob 0.4 --remode pixel -b 112
```
#### EfficientNet-B3 with RandAugment - 81.5 top-1, 95.7 top-5

The training of this model started with the same command line as EfficientNet-B2 w/ RA above. After almost three weeks of training the process crashed. The results weren't looking amazing so I resumed the training several times with tweaks to a few params (increase RE prob, decrease rand-aug, increase ema-decay). Nothing looked great. I ended up averaging the best checkpoints from all restarts. The result is mediocre at default res/crop but oddly performs much better with a full image test crop of 1.0. 

#### EfficientNet-B0 with RandAugment - 77.7 top-1, 95.3 top-5

[Michael Klachko](https://github.com/michaelklachko) achieved these results with the command line for B2 adapted for larger batch size, with the recommended B0 dropout rate of 0.2.

```bash
./distributed_train.sh 2 --data-dir /imagenet/ --model efficientnet_b0 -b 384 --sched step --epochs 450 --decay-epochs 2.4 --decay-rate .97 --opt rmsproptf --opt-eps .001 -j 8 --warmup-lr 1e-6 --weight-decay 1e-5 --drop 0.2 --drop-path 0.2 --model-ema --model-ema-decay 0.9999 --aa rand-m9-mstd0.5 --remode pixel --reprob 0.2 --amp --lr .048
```
#### ResNet50 with JSD loss and RandAugment (clean + 2x RA augs) - 79.04 top-1, 94.39 top-5

Trained on two older 1080Ti cards, this took a while. Only slightly, non statistically better ImageNet validation result than my first good AugMix training of 78.99. However, these weights are more robust on tests with ImageNetV2, ImageNet-Sketch, etc. Unlike my first AugMix runs, I've enabled SplitBatchNorm, disabled random erasing on the clean split, and cranked up random erasing prob on the 2 augmented paths.

```bash
./distributed_train.sh 2 --data-dir /imagenet -b 64 --model resnet50 --sched cosine --epochs 200 --lr 0.05 --amp --remode pixel --reprob 0.6 --aug-splits 3 --aa rand-m9-mstd0.5-inc1 --resplit --split-bn --loss jsd --dist-bn reduce
```
#### EfficientNet-ES (EdgeTPU-Small) with RandAugment - 78.066 top-1, 93.926 top-5

Trained by [Andrew Lavin](https://github.com/andravin) with 8 V100 cards. Model EMA was not used, final checkpoint is the average of 8 best checkpoints during training.

```bash
./distributed_train.sh 8 --data-dir /imagenet --model efficientnet_es -b 128 --sched step --epochs 450 --decay-epochs 2.4 --decay-rate .97 --opt rmsproptf --opt-eps .001 -j 8 --warmup-lr 1e-6 --weight-decay 1e-5 --drop 0.2 --drop-path 0.2  --aa rand-m9-mstd0.5 --remode pixel --reprob 0.2 --amp --lr .064
```
#### MobileNetV3-Large-100 - 75.766 top-1, 92.542 top-5

```bash
./distributed_train.sh 2 --data-dir /imagenet/ --model mobilenetv3_large_100 -b 512 --sched step --epochs 600 --decay-epochs 2.4 --decay-rate .973 --opt rmsproptf --opt-eps .001 -j 7 --warmup-lr 1e-6 --weight-decay 1e-5 --drop 0.2 --drop-path 0.2 --model-ema --model-ema-decay 0.9999 --aa rand-m9-mstd0.5 --remode pixel --reprob 0.2 --amp --lr .064 --lr-noise 0.42 0.9
```

#### ResNeXt-50 32x4d w/ RandAugment - 79.762 top-1, 94.60 top-5
These params will also work well for SE-ResNeXt-50 and SK-ResNeXt-50 and likely 101. I used them for the SK-ResNeXt-50 32x4d that I trained with 2 GPU using a slightly higher LR per effective batch size (lr=0.18, b=192 per GPU). The cmd line below are tuned for 8 GPU training.

```bash
./distributed_train.sh 8 --data-dir /imagenet --model resnext50_32x4d --lr 0.6 --warmup-epochs 5 --epochs 240 --weight-decay 1e-4 --sched cosine --reprob 0.4 --recount 3 --remode pixel --aa rand-m7-mstd0.5-inc1 -b 192 -j 6 --amp --dist-bn reduce
```

### Share and Load Models from the 🤗 Hugging Face Hub
https://huggingface.co/docs/timm/v1.0.32/hf_hub.md

# Sharing and Loading Models From the Hugging Face Hub

The `timm` library has a built-in integration with the Hugging Face Hub, making it easy to share and load models from the 🤗 Hub.

In this short guide, we'll see how to:
  1. Share a `timm` model on the Hub
  2. How to load that model back from the Hub

## Authenticating

First, you'll need to make sure you have the `huggingface_hub` package installed.

```bash
pip install huggingface_hub
```

Then, you'll need to authenticate yourself. You can do this by running the following command:

```bash
hf auth login
```

Or, if you're using a notebook, you can use the `notebook_login` helper:

```py
>>> from huggingface_hub import notebook_login
>>> notebook_login()
```

## Sharing a Model

```py
>>> import timm
>>> model = timm.create_model('resnet18', pretrained=True, num_classes=4)
```

Here is where you would normally train or fine-tune the model. We'll skip that for the sake of this tutorial.

Let's pretend we've now fine-tuned the model. The next step would be to push it to the Hub! We can do this with the `timm.models.push_to_hf_hub` function. The exported config describes the model as it is now (e.g. its number of classes, or input size and channels if it was changed), see [adapt and export models](model_adaptation).

```py
>>> model_cfg = dict(label_names=['a', 'b', 'c', 'd'])
>>> timm.models.push_to_hf_hub(model, 'resnet18-random', model_config=model_cfg)
```

Running the above would push the model to `<your-username>/resnet18-random` on the Hub. You can now share this model with your friends, or use it in your own code!

## Loading a Model

Loading a model from the Hub is as simple as calling `timm.create_model` with the Hub repo name, prefixed with `hf-hub:`, and `pretrained=True`. In this case, we'll use [`nateraw/resnet18-random`](https://huggingface.co/nateraw/resnet18-random), which is the model we just pushed to the Hub.

```py
>>> model_reloaded = timm.create_model('hf-hub:nateraw/resnet18-random', pretrained=True)
```

### Model Families
https://huggingface.co/docs/timm/v1.0.32/models.md
