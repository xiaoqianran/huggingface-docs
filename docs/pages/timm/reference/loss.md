# Losses

This page contains the API reference documentation for the classification losses included in `timm`, and an
overview of how they are created and configured through the loss factory.

## Usage

Losses are created by name with [`create_classification_loss`](#timm.loss.create_classification_loss).
`multi_label` selects between single-label targets (class indices, or dense soft distributions from Mixup/CutMix)
and multi-label targets (dense independent binary labels shaped `(B, C)`), with `loss_type=None` the factory picks
`ce` or `bce` accordingly. Loss specific arguments are prefixed with the loss name (`asl_*`, `poly_*`, `db_*`, ...)
and ignored by the other losses. The factory raises on combinations a loss doesn't support, e.g. class weights for
losses other than `bce` / multi-label `asl`, `bce_*` or `class_counts` arguments for other losses, or a multi-label
only loss without `multi_label` (or a single-label only loss with it).

```python
import torch
import timm
from timm.data import Mixup
from timm.loss import PolyCrossEntropy, create_classification_loss

# Single-label, class index targets. Label smoothing selects LabelSmoothingCrossEntropy.
criterion = create_classification_loss(smoothing=0.1)
loss = criterion(torch.randn(8, 1000), torch.randint(0, 1000, (8,)))

# Mixup/CutMix output dense soft targets with the smoothing already applied, SoftTargetCrossEntropy.
mixup_fn = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=1000)
criterion = create_classification_loss(smoothing=0.1, soft_targets=True)
images, target = mixup_fn(torch.randn(8, 3, 224, 224), torch.randint(0, 1000, (8,)))
loss = criterion(torch.randn(8, 1000), target)

# Multi-label, dense (B, C) binary targets. BCE by default, other losses by name.
criterion = create_classification_loss(multi_label=True)
criterion = create_classification_loss('asl', multi_label=True, asl_gamma_neg=4., asl_gamma_pos=1., asl_clip=0.05)
loss = criterion(torch.randn(8, 6), torch.randint(0, 2, (8, 6)).float())

# The training tasks create their criterion with the factory, multi_label is set by the task.
from timm.task import MultiLabelClassificationTask
model = timm.create_model('resnet18', num_classes=6)
task = MultiLabelClassificationTask(model, criterion_kwargs=dict(loss_type='zlpr'))

# Losses can also be constructed directly, note the class defaults can differ from the factory's (below).
criterion = PolyCrossEntropy(epsilon=2.)
```

The training script (`train.py`) maps its options to the loss factory as follows:

| CLI option or condition | Factory argument or effect |
|---|---|
| `--loss` | `loss_type` |
| `--task multilabel` | `multi_label=True` |
| `--smoothing` | `smoothing`, default 0.1 for single-label and 0 for multi-label training |
| Mixup or CutMix enabled | `soft_targets=True` |
| `--asl-*` | Corresponding `asl_*` arguments |
| `--poly-*` | Corresponding `poly_*` arguments |
| `--twoway-*` | Corresponding `twoway_*` arguments |
| `--db-*` | Corresponding `db_*` arguments |
| `--bce-sum` | `bce_sum` |
| `--bce-target-thresh` | `bce_target_thresh` |
| `--aug-splits` | `jsd_splits` |
| `--class-stats` | Class counts for the class weight functions below, and `class_counts` / `num_samples` for `db` |
| `--loss-pos-weight` | `pos_weight`, resolved by the class weight functions below |
| `--loss-class-weight` | `class_weight`, resolved by the class weight functions below |
| `--loss-weight-*` | Options for the class weight functions below |

See the [training docs](../training_script#multi-label-classification) for the command line usage.

### Loss types

`LOSS_TYPES` holds the names accepted by the factory and `MULTI_LABEL_LOSS_TYPES` the ones usable with
`multi_label=True`.

| `loss_type` | Class | Targets | Notes |
|---|---|---|---|
| `ce` | `nn.CrossEntropyLoss`, [`LabelSmoothingCrossEntropy`](#timm.loss.cross_entropy.LabelSmoothingCrossEntropy), [`SoftTargetCrossEntropy`](#timm.loss.cross_entropy.SoftTargetCrossEntropy) | Single-label | Softmax cross-entropy, the class depends on `smoothing` and `soft_targets`. Single-label default |
| `bce` | [`BinaryCrossEntropy`](#timm.loss.binary_cross_entropy.BinaryCrossEntropy) | Both | Sigmoid BCE, multi-label default. Class index targets are one-hot encoded, `bce_target_thresh` binarizes soft targets, `bce_sum` sums over classes before averaging over the batch |
| `asl` | [`AsymmetricLossMultiLabel`](#timm.loss.asymmetric_loss.AsymmetricLossMultiLabel), [`AsymmetricLossSingleLabel`](#timm.loss.asymmetric_loss.AsymmetricLossSingleLabel) | Both | [Asymmetric Loss](https://arxiv.org/abs/2009.14119), separate focusing for positives (`asl_gamma_pos`) and negatives (`asl_gamma_neg`), a probability margin on negatives (`asl_clip`, multi-label only). The single-label (softmax) variant needs class index targets, no Mixup/CutMix |
| `poly` | [`PolyBinaryCrossEntropy`](#timm.loss.poly_loss.PolyBinaryCrossEntropy), [`PolyCrossEntropy`](#timm.loss.poly_loss.PolyCrossEntropy) | Both | [Poly-1](https://arxiv.org/abs/2204.12511), adds `poly_epsilon * (1 - p_t)` to BCE / CE, `0` reduces to BCE / CE. Optional focal (`poly_gamma`) and balance (`poly_alpha`) terms for multi-label |
| `jsd` | [`JsdCrossEntropy`](#timm.loss.jsd.JsdCrossEntropy) | Single-label | CE on the clean split + Jensen-Shannon divergence across `jsd_splits` augmentation splits ([AugMix](https://arxiv.org/abs/1912.02781)) |
| `twoway` | [`TwoWayLoss`](#timm.loss.two_way_loss.TwoWayLoss) | Multi-label | [Two-way Multi-Label Loss](https://staff.aist.go.jp/takumi.kobayashi/publication/2023/CVPR2023.pdf), temperatures `twoway_tp` / `twoway_tn`, binary targets only |
| `zlpr` | [`ZlprLoss`](#timm.loss.zlpr_loss.ZlprLoss) | Multi-label | [ZLPR](https://arxiv.org/abs/2208.02955), multi-label extension of softmax CE w/o hyperparameters, binary targets only |
| `db` | [`DistributionBalancedLoss`](#timm.loss.distribution_balanced_loss.DistributionBalancedLoss) | Multi-label | [Distribution-Balanced Loss](https://arxiv.org/abs/2007.09654) for long-tailed data, needs `class_counts` and `num_samples` |

### Label smoothing and soft targets

`smoothing` defaults to 0 in the factory. For single-label targets the target class gets `1 - s + s / C` and the
others `s / C` (`LabelSmoothingCrossEntropy` is equivalent to `nn.CrossEntropyLoss(label_smoothing=s)`), `bce` uses
the same one-hot smoothing for class index targets. For multi-label targets each binary label is moved towards 0.5,
`y * (1 - s) + 0.5 * s`.

`timm.data.Mixup` applies its `label_smoothing` while mixing and outputs dense targets (with `multi_label=True` it mixes
and smooths dense multi-label targets). Create the loss with `soft_targets=True` in this case:

- **`ce`** becomes `SoftTargetCrossEntropy`.
- **`bce`, multi-label `asl`, `poly` and `db`** don't smooth the targets again.
- **Single-label `asl`** raises with `soft_targets`.
- **`twoway` / `zlpr`** raise with either `soft_targets` or `smoothing` as they binarize targets at 0.5.

The classes have their own defaults when constructed directly, `BinaryCrossEntropy`, `LabelSmoothingCrossEntropy`
and `JsdCrossEntropy` default to `smoothing=0.1` and `AsymmetricLossSingleLabel` to `eps=0.1` (its label smoothing).

### Class weighting

`pos_weight` multiplies the positive term of each class, balancing positives against negatives within a class.
`class_weight` multiplies the whole loss of each class, balancing the classes against each other. Both take a single
value or one value per class and are supported by `bce` and multi-label `asl`. They can be given explicitly or derived
from per-class positive counts with [`compute_class_weights`](#timm.loss.compute_class_weights), which returns the loss
argument the weights are for and the weights. Classes without positives are counted as having one, and `max_weight` caps
the final weights.

| `method` | Argument | Weights for a class w/ `n` positives |
|---|---|---|
| `neg_pos` | `pos_weight` | `((num_samples - n) / n) ** power` |
| `inv_freq` | `class_weight` | `(num_samples / n) ** power`, normalized to a mean of 1 |
| `effective_num` | `class_weight` | `(1 - beta) / (1 - beta ** n)` ([class-balanced](https://arxiv.org/abs/1901.05555)), normalized to a mean of 1 |

The methods are in `CLASS_WEIGHT_METHODS`, and `CLASS_WEIGHT_METHOD_KINDS` maps each to its loss argument.

- [`load_class_stats`](#timm.loss.load_class_stats) reads the counts from a JSON file with `pos_counts` and
  `num_samples` entries, as written by `class_weights.py` in the repository root.
- [`load_class_weights`](#timm.loss.load_class_weights) parses explicit weights (a number, a comma separated string,
  a list, or a JSON / text file).
- [`resolve_class_weights`](#timm.loss.resolve_class_weights) accepts either a method name or explicit weights,
  as `train.py` does for its flags.

The `db` loss takes the counts directly.

```python
import torch
from timm.loss import compute_class_weights, create_classification_loss, resolve_class_weights

pos_counts = [120, 3400, 560, 45, 980, 2100]  # positives per class
num_samples = 5000

kind, weights = compute_class_weights(pos_counts, num_samples, method='neg_pos', power=0.5)  # kind == 'pos_weight'
criterion = create_classification_loss(multi_label=True, pos_weight=weights)

# Method names (w/ class stats) or explicit weights, class_stats can be loaded w/ load_class_stats('stats.json')
class_stats = (torch.tensor(pos_counts), num_samples)
class_weight = resolve_class_weights('effective_num', 'class_weight', class_stats=class_stats, beta=0.999)
pos_weight = resolve_class_weights('2.0', 'pos_weight')
criterion = create_classification_loss('asl', multi_label=True, class_weight=class_weight, pos_weight=pos_weight)

criterion = create_classification_loss('db', multi_label=True, class_counts=pos_counts, num_samples=num_samples)
```

### Loss notes

- **Precision.** The multi-label ASL, Poly-1, DB, Two-way and ZLPR losses compute in `float32` regardless of the
  logit dtype, low precision (`float16`) ASL probabilities would otherwise underflow its log clamp.
- **Reduction.** Multi-label ASL supports these `asl_reduction` values:

  | Value | Over classes | Over the batch | Notes |
  |---|---|---|---|
  | `batchmean` | Sum | Mean | Default |
  | `sum` | Sum | Sum | Original ASL reduction; loss scales with batch size |
  | `mean` | Mean | Mean | Like BCE |

  Single-label ASL sums over classes and averages over the batch, the factory only accepts `batchmean` for it.
  `bce`, multi-label `poly` and `db` average over batch and classes (`bce_sum` sums over classes for `bce`).

- **Two-way** contrasts the hardest negative logit with the hardest positive logit across the classes of each sample
  and across the samples of each class, only samples / classes with a positive contribute. Its logits are ranking
  scores, not calibrated sigmoid probabilities, so thresholded metrics (F1) are not meaningful, use mAP.
- **ZLPR** pushes every positive logit above every negative one with 0 as the decision threshold, so logits > 0
  (sigmoid > 0.5) predict positives.
- **DB** weights each (sample, class) term by the ratio of class-level to instance-level sampling probability,
  accounting for label co-occurrence, shifts the logits by a class prior (`db_init_bias`) and scales the negative
  logits (`db_neg_scale`). Counts are clamped to `[1, num_samples - 1]`. The re-balancing map parameters and the
  focal balance are class arguments, not exposed by the factory.
- **JSD** expects the batch as `jsd_splits` equal splits with the clean images first (as `fast_collate` arranges
  `AugMixDataset` samples), the CE term uses only the clean split. The JSD weight (`alpha=12`) is a class argument.

## API

### Factory functions[[timm.loss.create_classification_loss]]

#### timm.loss.create_classification_loss[[timm.loss.create_classification_loss]]

```python
timm.loss.create_classification_loss(loss_type: typing.Optional[str] = None, multi_label: bool = False, smoothing: float = 0.0, soft_targets: bool = False, class_weight: typing.Union[torch.Tensor, float, typing.Sequence[float], NoneType] = None, pos_weight: typing.Union[torch.Tensor, float, typing.Sequence[float], NoneType] = None, bce_target_thresh: typing.Optional[float] = None, bce_sum: bool = False, asl_gamma_pos: float = 1.0, asl_gamma_neg: float = 4.0, asl_clip: typing.Optional[float] = 0.05, asl_reduction: str = 'batchmean', poly_epsilon: float = 2.0, poly_gamma: float = 0.0, poly_alpha: typing.Optional[float] = None, jsd_splits: int = 0, twoway_tp: float = 4.0, twoway_tn: float = 1.0, class_counts: typing.Union[torch.Tensor, typing.Sequence[float], NoneType] = None, num_samples: typing.Optional[int] = None, db_neg_scale: float = 2.0, db_init_bias: float = 0.05, db_focal_gamma: float = 2.0)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/_loss_factory.py#L31)

**Parameters:**

loss_type : One of LOSS_TYPES, None selects 'bce' for multi-label and 'ce' for single-label targets. 'ce': softmax cross-entropy (label smoothing / soft target variants as needed), 'bce': binary cross-entropy (bce_* args), 'asl': Asymmetric Loss, AsymmetricLossMultiLabel for multi-label targets, else the softmax AsymmetricLossSingleLabel, class index targets only, no Mixup/CutMix (asl_* args), 'poly': Poly-1 loss, PolyBinaryCrossEntropy (sigmoid) for multi-label targets, else the softmax PolyCrossEntropy (poly_* args), 'jsd': Jensen-Shannon divergence + CE over augmentation splits, single-label (jsd_splits), 'twoway': Two-way loss, binary multi-label targets only (twoway_* args), 'zlpr': ZLPR loss, binary multi-label targets only, 'db': Distribution-Balanced loss, multi-label (class_counts, num_samples, db_* args).

multi_label : Targets are dense independent binary labels shaped (B, C).

smoothing : Label smoothing factor. Ignored when soft_targets is set, since Mixup/CutMix already apply it while producing the soft targets.

soft_targets : Targets arrive as dense soft distributions from Mixup/CutMix rather than class indices.

class_weight : Per-class loss weight, a single value or one per class ('bce' and multi-label 'asl').

pos_weight : Positive term weight, a single value or one per class ('bce' and multi-label 'asl').

bce_target_thresh : Binarize soft targets above this value ('bce' only).

bce_sum : Sum the loss over classes before averaging over the batch ('bce' only).

asl_gamma_pos : Focusing parameter for positive targets ('asl' only).

asl_gamma_neg : Focusing parameter for negative targets ('asl' only).

asl_clip : Probability margin shifted onto negatives, None or 0 disables (multi-label 'asl' only).

asl_reduction : 'batchmean' (sum over classes, mean over batch), 'sum' (original ASL), or 'mean' (multi-label 'asl' only, single-label ASL always uses 'batchmean').

poly_epsilon : Poly-1 coefficient, 0 reduces to CE / BCE ('poly' only).

poly_gamma : Focusing parameter, 0 disables the focal term (multi-label 'poly' only).

poly_alpha : Positive / negative balance weight, None disables it (multi-label 'poly' only).

jsd_splits : Number of augmentation splits, must be > 1 ('jsd' only).

twoway_tp : Positive logit temperature ('twoway' only).

twoway_tn : Negative logit temperature ('twoway' only).

class_counts : Positive training sample count per class ('db' only).

num_samples : Number of training samples class_counts were taken over ('db' only).

db_neg_scale : Negative-tolerant logit scale, 1 disables ('db' only).

db_init_bias : Class prior logit shift factor, 0 disables ('db' only).

db_focal_gamma : Focusing parameter, 0 disables the focal term ('db' only).

Create the training criterion for a classification task.

### Class weight functions[[timm.loss.compute_class_weights]]

#### timm.loss.compute_class_weights[[timm.loss.compute_class_weights]]

```python
timm.loss.compute_class_weights(pos_counts: typing.Union[torch.Tensor, typing.Sequence[float]], num_samples: int, method: str = 'neg_pos', power: float = 1.0, beta: float = 0.999, max_weight: typing.Optional[float] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/class_weights.py#L19)

**Parameters:**

pos_counts : Number of positive samples per class (the class frequency for single-label targets).

num_samples : Number of samples the counts were taken over.

method : One of 'neg_pos': pos_weight = (negatives / positives) ** power, balances positive and negative terms of each class, 'inv_freq': class_weight proportional to (num_samples / positives) ** power, mean 1, 'effective_num': class-balanced class_weight from the effective number of samples (1 - beta ** n) / (1 - beta), https://arxiv.org/abs/1901.05555, mean 1.

power : Exponent for 'neg_pos' and 'inv_freq', 0.5 gives a softer (square root) re-weighting.

beta : Effective number hyperparameter for 'effective_num'.

max_weight : Cap applied to the final weights.

**Returns:**

The loss argument the weights are for ('pos_weight' or 'class_weight') and the float32 weights.

Compute per-class loss weights from positive label counts.

Classes without any positives are treated as having one, and every weight is capped at max_weight if set.

#### timm.loss.load_class_stats[[timm.loss.load_class_stats]]

```python
timm.loss.load_class_stats(path: typing.Optional[str])
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/class_weights.py#L71)

**Parameters:**

path : JSON file with 'pos_counts' and 'num_samples' entries. None or an empty string returns None.

**Returns:**

The float32 counts and the number of samples they were taken over.

Load per-class positive counts and the sample count from a class_weights.py stats file.

#### timm.loss.load_class_weights[[timm.loss.load_class_weights]]

```python
timm.loss.load_class_weights(value: typing.Union[str, float, typing.Sequence[float], torch.Tensor, NoneType], key: str = 'class_weight')
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/class_weights.py#L94)

**Parameters:**

value : Weight value, list, or path. None or an empty string returns None.

key : Entry to read from JSON objects, e.g. 'pos_weight' or 'class_weight'.

**Returns:**

A float for a single value (broadcast over classes), else a 1-D float32 tensor.

Parse loss weights from a number, a comma separated list, or a file.

Files are JSON (a list, or an object holding the list under `key`, as written by class_weights.py) or text
with comma / whitespace separated numbers.

#### timm.loss.resolve_class_weights[[timm.loss.resolve_class_weights]]

```python
timm.loss.resolve_class_weights(value: typing.Union[str, float, typing.Sequence[float], torch.Tensor, NoneType], kind: str = 'class_weight', class_stats: typing.Optional[typing.Tuple[torch.Tensor, int]] = None, power: float = 1.0, beta: float = 0.999, max_weight: typing.Optional[float] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/class_weights.py#L140)

**Parameters:**

value : A method in CLASS_WEIGHT_METHODS, or explicit weights for load_class_weights().

kind : The loss argument being resolved, 'pos_weight' or 'class_weight'.

class_stats : (counts, num_samples) from load_class_stats(), required for method names.

power : See compute_class_weights().

beta : See compute_class_weights().

max_weight : See compute_class_weights().

Resolve loss weights given as a method name (computed from class stats) or as explicit weights.

### Single-label Loss Classes[[timm.loss.LabelSmoothingCrossEntropy]]

#### timm.loss.LabelSmoothingCrossEntropy[[timm.loss.LabelSmoothingCrossEntropy]]

```python
timm.loss.LabelSmoothingCrossEntropy(smoothing = 0.1)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/cross_entropy.py#L11)

NLL loss with label smoothing.

#### timm.loss.SoftTargetCrossEntropy[[timm.loss.SoftTargetCrossEntropy]]

```python
timm.loss.SoftTargetCrossEntropy()
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/cross_entropy.py#L29)

#### timm.loss.AsymmetricLossSingleLabel[[timm.loss.AsymmetricLossSingleLabel]]

```python
timm.loss.AsymmetricLossSingleLabel(gamma_pos = 1, gamma_neg = 4, eps: float = 0.1, reduction = 'mean')
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/asymmetric_loss.py#L102)

#### forward[[timm.loss.AsymmetricLossSingleLabel.forward]]

```python
forward(inputs, target, reduction = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/asymmetric_loss.py#L113)

"
Parameters
----------
x: input logits
y: targets (1-hot vector)

#### timm.loss.JsdCrossEntropy[[timm.loss.JsdCrossEntropy]]

```python
timm.loss.JsdCrossEntropy(num_splits = 3, alpha = 12, smoothing = 0.1)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/jsd.py#L8)

Jensen-Shannon Divergence + Cross-Entropy Loss

Based on impl here: https://github.com/google-research/augmix/blob/master/imagenet.py
From paper: 'AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty -
https://arxiv.org/abs/1912.02781

Hacked together by / Copyright 2020 Ross Wightman

#### timm.loss.PolyCrossEntropy[[timm.loss.PolyCrossEntropy]]

```python
timm.loss.PolyCrossEntropy(epsilon: float = 2.0, smoothing: float = 0.0, reduction: str = 'mean')
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/poly_loss.py#L19)

**Parameters:**

epsilon : Poly-1 coefficient, 0 is plain cross-entropy.

smoothing : Label smoothing applied to class index targets. Dense targets are assumed to be softened upstream (e.g. by Mixup/CutMix).

reduction : 'mean' or 'sum' over the batch, or 'none' for per-sample losses.

Poly-1 softmax cross-entropy, CE + epsilon * (1 - p_t), for single-label classification.

p_t is the target-weighted softmax probability sum_c(t_c * p_c), so label smoothing and soft (Mixup/CutMix)
targets apply to both terms, as in the reference.

#### forward[[timm.loss.PolyCrossEntropy.forward]]

```python
forward(x: Tensor, target: Tensor)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/poly_loss.py#L41)

**Parameters:**

x : Input logits (batch_size, num_classes).

target : Class indices (batch_size,) or dense target distributions (batch_size, num_classes).

### Multi-label Loss Classes[[timm.loss.BinaryCrossEntropy]]

#### timm.loss.BinaryCrossEntropy[[timm.loss.BinaryCrossEntropy]]

```python
timm.loss.BinaryCrossEntropy(smoothing = 0.1, target_threshold: typing.Optional[float] = None, weight: typing.Optional[torch.Tensor] = None, reduction: str = 'mean', sum_classes: bool = False, pos_weight: typing.Union[torch.Tensor, float, NoneType] = None, smooth_dense: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/binary_cross_entropy.py#L12)

**Parameters:**

smoothing : Label smoothing applied while one-hot encoding index targets. Dense targets are assumed to be softened upstream (e.g. by Mixup/CutMix) unless smooth_dense is set.

target_threshold : Binarize (soft) targets above this value.

weight : Per-class rescaling weight.

reduction : Loss reduction.

sum_classes : Sum the loss over classes before averaging over the batch.

pos_weight : Positive class weight.

smooth_dense : Also apply smoothing to targets that already match the logit shape (multi-label), moving each binary target towards 0.5.

BCE with optional one-hot from dense targets, label smoothing, thresholding
NOTE for experiments comparing CE to BCE /w label smoothing, may remove

#### timm.loss.AsymmetricLossMultiLabel[[timm.loss.AsymmetricLossMultiLabel]]

```python
timm.loss.AsymmetricLossMultiLabel(gamma_neg: float = 4, gamma_pos: float = 1, clip: typing.Optional[float] = 0.05, eps: float = 1e-08, disable_torch_grad_focal_loss: bool = False, smoothing: float = 0.0, reduction: str = 'batchmean', weight: typing.Optional[torch.Tensor] = None, pos_weight: typing.Union[torch.Tensor, float, NoneType] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/asymmetric_loss.py#L7)

**Parameters:**

gamma_neg : Focusing parameter for negative targets.

gamma_pos : Focusing parameter for positive targets.

clip : Probability margin shifted onto negatives (asymmetric clipping), disabled if None or 0.

eps : Minimum probability clamped to before the log.

disable_torch_grad_focal_loss : Don't backprop through the focusing weights.

smoothing : Label smoothing, moves each (dense, independent binary) target towards 0.5.

reduction : 'batchmean' sums over classes and averages over the batch, 'sum' sums over batch and classes (the original ASL reduction, scales with batch size), 'mean' averages over batch and classes, 'none' keeps the per-element loss.

weight : Per-class rescaling weight.

pos_weight : Weight of the positive term, a single value or one per class.

Asymmetric Loss (ASL) for multi-label classification, https://arxiv.org/abs/2009.14119

#### forward[[timm.loss.AsymmetricLossMultiLabel.forward]]

```python
forward(x: Tensor, y: Tensor)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/asymmetric_loss.py#L52)

**Parameters:**

x : Input logits (batch_size, num_classes).

y : Dense (multi-hot or soft) targets (batch_size, num_classes).

#### timm.loss.PolyBinaryCrossEntropy[[timm.loss.PolyBinaryCrossEntropy]]

```python
timm.loss.PolyBinaryCrossEntropy(epsilon: float = 2.0, gamma: float = 0.0, alpha: typing.Optional[float] = None, smoothing: float = 0.0, reduction: str = 'mean')
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/poly_loss.py#L64)

**Parameters:**

epsilon : Poly-1 coefficient, 0 is plain BCE (or focal loss).

gamma : Focusing parameter, 0 disables the focal term.

alpha : Positive / negative balance weight, None disables it.

smoothing : Label smoothing, moves each (dense, independent binary) target towards 0.5.

reduction : 'mean' averages over batch and classes (as BCE), 'batchmean' sums over classes and averages over the batch, 'sum' sums over both, 'none' keeps the per-element loss.

Poly-1 sigmoid (focal) loss, FL + epsilon * (1 - p_t) ** (gamma + 1), for multi-label classification.

With gamma = 0 this is BCE + epsilon * (1 - p_t) per class. With alpha set, positives are weighted by alpha
and negatives by 1 - alpha in both terms, as in the reference.

#### forward[[timm.loss.PolyBinaryCrossEntropy.forward]]

```python
forward(x: Tensor, target: Tensor)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/poly_loss.py#L98)

**Parameters:**

x : Input logits (batch_size, num_classes).

target : Dense (multi-hot or soft) targets (batch_size, num_classes).

#### timm.loss.DistributionBalancedLoss[[timm.loss.DistributionBalancedLoss]]

```python
timm.loss.DistributionBalancedLoss(class_counts: typing.Union[torch.Tensor, typing.Sequence[float]], num_samples: int, map_alpha: float = 0.1, map_beta: float = 10.0, map_mu: float = 0.2, neg_scale: float = 2.0, init_bias: float = 0.05, focal_gamma: float = 2.0, focal_balance: float = 2.0, smoothing: float = 0.0, reduction: str = 'mean')
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/distribution_balanced_loss.py#L16)

**Parameters:**

class_counts : Positive sample count per class over the training set.

num_samples : Number of training samples the counts were taken over.

map_alpha : Minimum weight of the re-balancing map.

map_beta : Scale of the re-balancing map.

map_mu : Threshold of the re-balancing map.

neg_scale : Negative logit scale (lambda), 1 disables the negative-tolerant scaling.

init_bias : Class prior logit shift factor (kappa), 0 disables it.

focal_gamma : Focusing parameter, 0 disables the focal term (and focal_balance).

focal_balance : Constant scale of the focal loss.

smoothing : Label smoothing, moves each target towards 0.5.

reduction : 'mean' averages over batch and classes (the reference scale), 'batchmean' sums over classes and averages over the batch, 'sum' sums over both, 'none' keeps the per-element loss.

Distribution-Balanced (DB) loss for long-tailed multi-label classification.

Sigmoid BCE with two additions:
* Re-balanced weighting: each (sample, class) term is weighted by the ratio of the class-level sampling
  probability 1 / n_i to the sample's instance-level one sum_j(y_j / n_j), which accounts for the label
  co-occurrence of each sample, smoothed as alpha + sigmoid(beta * (r - mu)).
* Negative-tolerant regularization: logits are shifted by a class prior bias, and negative terms use a
  scaled logit, softplus(neg_scale * z) / neg_scale, so the many negatives of rare classes are not
  over-suppressed.
An optional focal term (1 - p_t) ** gamma follows the reference DB configuration.

Soft targets (Mixup/CutMix) weight the positive and negative terms, the re-balancing weights use the
targets as given. Both match the reference for binary targets.

#### forward[[timm.loss.DistributionBalancedLoss.forward]]

```python
forward(x: Tensor, target: Tensor)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/distribution_balanced_loss.py#L84)

**Parameters:**

x : Input logits (batch_size, num_classes).

target : Dense (multi-hot or soft) targets (batch_size, num_classes).

#### timm.loss.TwoWayLoss[[timm.loss.TwoWayLoss]]

```python
timm.loss.TwoWayLoss(tp: float = 4.0, tn: float = 1.0)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/two_way_loss.py#L17)

**Parameters:**

tp : Temperature of the soft-min over positive logits.

tn : Temperature of the soft-max over negative logits.

Two-way multi-label loss.

Contrasts the hardest (soft-max) negative logit with the hardest (soft-min) positive logit in two directions,
across the classes of each sample and across the samples of each class in the batch. Only samples / classes
with at least one positive contribute to the respective direction.

Targets are binarized, entries above 0.5 are positives. Logits are ranking scores, they are not calibrated
as independent sigmoid probabilities.

#### forward[[timm.loss.TwoWayLoss.forward]]

```python
forward(x: Tensor, target: Tensor)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/two_way_loss.py#L38)

**Parameters:**

x : Input logits (batch_size, num_classes).

target : Dense binary targets (batch_size, num_classes).

#### timm.loss.ZlprLoss[[timm.loss.ZlprLoss]]

```python
timm.loss.ZlprLoss(*args, **kwargs)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/zlpr_loss.py#L9)

ZLPR loss, the multi-label extension of softmax cross-entropy.

Per sample, log(1 + sum_neg exp(s_j)) + log(1 + sum_pos exp(-s_i)). Every positive logit is pushed above
every negative one and 0 acts as the decision threshold, so logits > 0 (sigmoid > 0.5) predict positives.
No hyperparameters, and the loss does not grow with the number of negative classes like per-class BCE.

Targets are binarized, entries above 0.5 are positives.

#### forward[[timm.loss.ZlprLoss.forward]]

```python
forward(x: Tensor, target: Tensor)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/loss/zlpr_loss.py#L19)

**Parameters:**

x : Input logits (batch_size, num_classes).

target : Dense binary targets (batch_size, num_classes).

### Optimizers
https://huggingface.co/docs/timm/v1.0.32/reference/optimizers.md

# Optimization

This page contains the API reference documentation for the optimizers included in `timm`, and an overview of how
they are selected and configured through the optimizer factory.

## Usage

Optimizers are created by name with [`create_optimizer_v2`](#timm.optim.create_optimizer_v2). Given a model, the
factory builds the parameter groups (weight decay exclusions, optional layer-wise learning rate decay) before
constructing the optimizer. Optimizer specific arguments pass through as keyword arguments.

```python
import timm
from timm.optim import create_optimizer_v2, list_optimizers

model = timm.create_model('vit_base_patch16_224')

# AdamW. 1D params (biases, norm scales) and params in model.no_weight_decay() are excluded from weight decay.
optimizer = create_optimizer_v2(model, opt='adamw', lr=1e-3, weight_decay=0.05)

# Layer-wise learning rate decay (fine-tuning), per-layer lr scales from the model's group_matcher().
optimizer = create_optimizer_v2(model, opt='adamw', lr=1e-3, weight_decay=0.05, layer_decay=0.75)

# Optimizer specific arguments are passed through.
optimizer = create_optimizer_v2(model, opt='lamb', lr=5e-3, weight_decay=0.02, trust_clip=True)

# A list of params or param groups can be passed instead of a model, weight decay grouping is then up to the caller.
optimizer = create_optimizer_v2(model.parameters(), opt='sgd', lr=0.1, momentum=0.9)

# All registered names, optionally with a description.
print(list_optimizers(with_description=True))
```

The training script (`train.py`) exposes the same through these flags:

- **`--opt`** selects the optimizer.
- **`--lr`** sets the learning rate.
- **`--weight-decay`** sets weight decay.
- **`--momentum`** sets momentum.
- **`--opt-eps`** sets epsilon (`eps`).
- **`--opt-betas`** sets the beta coefficients (`betas`).
- **`--layer-decay`** sets layer-wise learning rate decay.
- **`--opt-kwargs key=value ...`** passes any other optimizer arguments.

### Naming conventions

Registered names are lower case, a base optimizer name plus modifiers:

| Modifier | Meaning | Examples |
|---|---|---|
| `c` prefix | Cautious variant, the update is masked where its sign disagrees with the gradient ([Cautious Optimizers](https://arxiv.org/abs/2411.16085)) | `cadamw`, `clion`, `cmars`, `cadopt` |
| `w` suffix | Decoupled (AdamW style) weight decay, for optimizers that default to coupled L2 decay | `sgdw`, `lambw`, `adoptw`, `novogradw`, `rmsproptfw` |
| `c` suffix | Corrected weight decay, the decay is scaled by `lr² / max_lr` instead of `lr` ([Why Gradients Rapidly Increase Near the End of Training](https://arxiv.org/abs/2506.02285)) | `adamc`, `nadamc`, `sgdc`, `lionc`, `adoptc`, `kronc` |
| `n` prefix | Nesterov momentum (SGD, LARS and Muon families) | `nesterov`, `nlars`, `nmuon`, `nadamuon` |
| `lookahead_` prefix | Wrap the optimizer in [`Lookahead`](#timm.optim.lookahead.Lookahead) | `lookahead_adamw` |
| `fused` prefix | NVIDIA Apex fused implementation (requires `apex`) | `fusedadamw`, `fusedlamb` |
| `bnb` prefix | bitsandbytes implementation, `8bit` suffix for 8-bit state (requires `bitsandbytes`) | `bnbadamw`, `bnbadamw8bit` |

A few names predate the conventions: `lambc` and `larc` are LAMB / LARS with trust ratio clipping (the corrected
decay LAMB variant is `lambcd`), `momentum` is SGD with classical momentum and `sgd` is SGD with Nesterov momentum.
The `legacy` implementations in the table below predate their inclusion in PyTorch.

### Optimizer families

| Names | Implementation | Notes |
|---|---|---|
| `adamw`, `adam`, `nadam`, `radam`, `radamw`, `adamax`, `adadelta`, `adagrad`, `rmsprop`, `sgd`, `momentum`, `nesterov` | `torch.optim` | |
| `adamwlegacy`, `adamc`, `cadamw`, `cadamc` | [`AdamWLegacy`](#timm.optim.adamw.AdamWLegacy) | AdamW with caution, corrected decay, update clipping, `capturable` |
| `nadamw`, `nadamc`, `cnadamw`, `cnadamc` | [`NAdamW`](#timm.optim.nadamw.NAdamW) | AdamW with Nesterov momentum (MLCommons algorithmic-efficiency form) |
| `adopt`, `adoptw`, `adoptc`, `cadopt`, `cadoptw`, `cadoptc` | [`Adopt`](#timm.optim.adopt.Adopt) | Adam variant that converges for any β2 |
| `adan`, `adanw`, `cadan`, `cadanw` | [`Adan`](#timm.optim.adan.Adan) | Adaptive Nesterov momentum |
| `adabelief`, `radabelief` | [`AdaBelief`](#timm.optim.adabelief.AdaBelief) | `radabelief` adds RAdam style rectification |
| `adafactor`, `cadafactor` | [`Adafactor`](#timm.optim.adafactor.Adafactor) | fairseq Adafactor, relative step size when `lr=None` |
| `adafactorbv`, `adafactorbvc`, `cadafactorbv`, `cadafactorbvc` | [`AdafactorBigVision`](#timm.optim.adafactor_bv.AdafactorBigVision) | Big Vision Adafactor, factored second moments, low precision momentum, update clipping |
| `adamp`, `cadamp`, `sgdp`, `csgdp` | [`AdamP`](#timm.optim.adamp.AdamP), [`SGDP`](#timm.optim.sgdp.SGDP) | Projection of the update for scale invariant weights |
| `adahessian` | [`Adahessian`](#timm.optim.adahessian.Adahessian) | Second order, requires a closure (`is_second_order`) |
| `kron`, `kronw`, `kronc` | [`Kron`](#timm.optim.kron.Kron) | PSGD with a Kronecker-factored preconditioner |
| `lamb`, `lambc`, `lambw`, `lambcw`, `lambcd`, `clamb`, `clambw` | [`Lamb`](#timm.optim.lamb.Lamb) | Layer-wise adaptive moments, `trust_clip` variants (`lambc`, `lambcw`) |
| `laprop`, `lapropc`, `claprop` | [`LaProp`](#timm.optim.laprop.LaProp) | Momentum and adaptivity separated |
| `lars`, `larc`, `nlars`, `nlarc` | [`Lars`](#timm.optim.lars.Lars) | Layer-wise adaptive rate scaling, `trust_clip` variants (`larc`, `nlarc`) |
| `lion`, `lionc`, `clion`, `clionc` | [`Lion`](#timm.optim.lion.Lion) | Evolved sign momentum |
| `madgrad`, `madgradw` | [`MADGRAD`](#timm.optim.madgrad.MADGRAD) | Momentum based dual averaging |
| `mars`, `cmars` | [`Mars`](#timm.optim.mars.Mars) | Variance reduction, AdamW or Lion style update |
| `muon`, `nmuon`, `adamuon`, `nadamuon` | [`Muon`](#timm.optim.muon.Muon) | Newton-Schulz orthogonalized momentum for 2D+ weights, AdamW / NAdamW fallback for 1D params |
| `novograd`, `novogradw`, `novogradc` | [`NvNovoGrad`](#timm.optim.nvnovograd.NvNovoGrad) | Layer-wise normalized moments |
| `rmsproptf`, `rmsproptfw`, `rmsproptfc`, `crmsproptf` | [`RMSpropTF`](#timm.optim.rmsprop_tf.RMSpropTF) | TensorFlow ordering of ops and eps handling, lr folded into the momentum buffer |
| `sgdw`, `nesterovw`, `sgdc`, `csgdw`, `csgdc` | [`SGDW`](#timm.optim.sgdw.SGDW) | SGD with decoupled weight decay |
| `nadamlegacy`, `radamlegacy` | [`NAdamLegacy`](#timm.optim.nadam.NAdamLegacy), [`RAdamLegacy`](#timm.optim.radam.RAdamLegacy) | Reference implementations, superseded by `torch.optim` |
| `fused*`, `bnb*` | NVIDIA Apex, bitsandbytes | Registered when the package is installed |

### Common options

Most `timm` optimizers share a set of options beyond the usual `lr`, `weight_decay`, `betas` and `eps`. Which
optimizers accept which can be checked in the class signatures below, the factory raises on unsupported arguments.

- **`caution`** applies the cautious update mask, equivalent to the `c` prefixed registry names.
- **`corrected_weight_decay`** scales decoupled weight decay by `lr² / max_lr` instead of `lr` (the `c` suffixed
  names), so the effective decay follows the learning rate schedule. `max_lr` is the learning rate the optimizer
  was constructed with, construct it with the peak schedule lr (as `train.py` does). It is kept in each param group
  (`max_lr_snapshot`) and saved / restored with the optimizer state.
- **`decoupled_decay`** (or `decoupled`) switches optimizers that default to coupled L2 decay to AdamW style decay
  (the `w` suffixed names).
- **`foreach`** selects the multi-tensor implementation. By default (`None`) it is used on CUDA and other devices
  with foreach kernels, matching `torch.optim`, unless unsupported by the configuration (a tensor `lr` without
  `capturable`, or `caution` on a PyTorch version without the required `_foreach_maximum_` overload). The
  multi-tensor step is run in chunks of parameters sized so each chunk's working set stays in the GPU L2 cache,
  which is faster than streaming every parameter through memory once per op for large models. The chunk size is
  derived from the device L2 cache size (PyTorch >= 2.5) and chunking is skipped on devices where the resulting
  chunk would be below 4M elements. `TIMM_FOREACH_CHUNK_SIZE=<elements>` overrides the chunk size, `0` disables
  chunking.
- **`capturable`** (AdamWLegacy, NAdamW, Adopt, Muon) keeps the step count on the device so the step can be captured
  in a CUDA graph. All optimizers accept an `lr` given as a 0-dim tensor, updated in place by a schedule, for use
  with `torch.compile` and CUDA graphs.
- **`clipping_threshold`** (AdamWLegacy, NAdamW, AdafactorBigVision) clips the update by its RMS,
  `update / max(1, rms / threshold)` with `rms` the RMS of the second-moment normalized gradient, per tensor
  ([StableAdamW](https://arxiv.org/abs/2304.13013), Adafactor). `1.0` as in the papers. As in Adafactor, the
  (decoupled) weight decay is not clipped, StableAdamW also scales the decay by the clipped learning rate.
- **`maximize`** maximizes the objective instead of minimizing.

Low precision parameters (`bfloat16`, `float16`) are supported throughout:

- **AdaBelief, RAdamLegacy and Adafactor** keep their state in `float32` for low precision params.
- **AdafactorBigVision** keeps its momentum in a reduced precision (`momentum_dtype`).
- **Kron** has separate `mu_dtype` / `precond_dtype` options.

These state dtypes are preserved by `load_state_dict` (PyTorch's default loader casts state to the param dtype).
The step functions avoid host syncs (data dependent Python branches on device tensors), AdamP / SGDP's projection
check is the exception.

### Parameter groups

When given a model, `create_optimizer_v2` groups parameters with
[`param_groups_weight_decay`](#timm.optim.param_groups_weight_decay) (no decay for 1D params and the model's
`no_weight_decay()` set) or, with `layer_decay` set,
[`param_groups_layer_decay`](#timm.optim.param_groups_layer_decay), which assigns a learning rate scale of
`layer_decay ** (num_layers - layer_id)` per layer using the model's `group_matcher()`. Models without a
`group_matcher()` fall back to [`auto_group_layers`](#timm.optim.auto_group_layers), which needs the model's
`pretrained_cfg['classifier']` to separate the head. For hybrid optimizers (Muon) the `fallback_list` and
`fallback_no_weight_decay` arguments route parameters to the fallback (AdamW) optimizer.

## API

### Factory functions[[timm.optim.create_optimizer_v2]]

#### timm.optim.create_optimizer_v2[[timm.optim.create_optimizer_v2]]

```python
timm.optim.create_optimizer_v2(model_or_params: typing.Union[torch.nn.Module, torch.optim.optimizer.ParamsT], opt: str = 'sgd', lr: typing.Optional[float] = None, weight_decay: float = 0.0, momentum: float = 0.9, foreach: typing.Optional[bool] = None, filter_bias_and_bn: bool = True, fallback_list: typing.Collection[str] = (), fallback_no_weight_decay: bool = False, layer_decay: typing.Optional[float] = None, layer_decay_min_scale: float = 0.0, layer_decay_no_opt_scale: typing.Optional[float] = None, param_group_fn: typing.Optional[typing.Callable[[torch.nn.Module], torch.optim.optimizer.ParamsT]] = None, **kwargs: typing.Any)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/_optim_factory.py#L1242)

**Parameters:**

model_or_params : A PyTorch model or an iterable of parameters/parameter groups. If a model is provided, parameters will be automatically extracted and grouped based on the other arguments.

opt : Name of the optimizer to create (e.g., 'adam', 'adamw', 'sgd'). Use list_optimizers() to see available options.

lr : Learning rate. If None, will use the optimizer's default.

weight_decay : Weight decay factor. Will be used to create param groups if model_or_params is a model.

momentum : Momentum factor for optimizers that support it. Only used if the chosen optimizer accepts a momentum parameter.

foreach : Enable/disable foreach (multi-tensor) implementation if available. If None, will use optimizer-specific defaults.

filter_bias_and_bn : If True, bias, norm layer parameters (all 1d params) will not have weight decay applied. Only used when model_or_params is a model and weight_decay > 0.

fallback_list : Collection of parameter name patterns to use fallback optimizer for hybrid optimizers (e.g., AdamW for Muon). Supports wildcard matching.

fallback_no_weight_decay : If True, params in model's no_weight_decay() list will use fallback optimizer for hybrid optimizers (e.g., AdamW for Muon).

layer_decay : Optional layer-wise learning rate decay factor. If provided, learning rates will be scaled by layer_decay^(max_depth - layer_depth). Only used when model_or_params is a model.

param_group_fn : Optional function to create custom parameter groups. If provided, other parameter grouping options will be ignored.

- ****kwargs** : Additional optimizer-specific arguments (e.g., betas for Adam).

**Returns:**

Configured optimizer instance.

Create an optimizer instance via timm registry.

Creates and configures an optimizer with appropriate parameter groups and settings.
Supports automatic parameter group creation for weight decay and layer-wise learning
rates, as well as custom parameter grouping.

Examples:

AdamW from a model, the parameter groups are created automatically:

```python
optimizer = create_optimizer_v2(model, 'adamw', lr=1e-3)
```

SGD with momentum and weight decay:

```python
optimizer = create_optimizer_v2(model, 'sgd', lr=0.1, momentum=0.9, weight_decay=1e-4)
```

Adam with layer-wise learning rate decay:

```python
optimizer = create_optimizer_v2(model, 'adam', lr=1e-3, layer_decay=0.7)
```

Custom parameter groups:

```python
def group_fn(model):
    return [
        {'params': model.backbone.parameters(), 'lr': 1e-4},
        {'params': model.head.parameters(), 'lr': 1e-3},
    ]

optimizer = create_optimizer_v2(model, 'sgd', param_group_fn=group_fn)
```

Note:
Parameter group handling precedence:
1. If param_group_fn is provided, it will be used exclusively
2. If layer_decay is provided, layer-wise groups will be created
3. If weight_decay > 0 and filter_bias_and_bn is True, weight decay groups will be created
4. Otherwise, all parameters will be in a single group

#### timm.optim.list_optimizers[[timm.optim.list_optimizers]]

```python
timm.optim.list_optimizers(filter: typing.Union[str, typing.List[str]] = '', exclude_filters: typing.Optional[typing.List[str]] = None, with_description: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/_optim_factory.py#L1137)

**Parameters:**

filter : Wildcard style filter string or list of filter strings (e.g., 'adam*' for all Adam variants, or ['adam*', '*8bit'] for Adam variants and 8-bit optimizers). Empty string means no filtering.

exclude_filters : Optional list of wildcard patterns to exclude. For example, ['*8bit', 'fused*'] would exclude 8-bit and fused implementations.

with_description : If True, returns tuples of (name, description) instead of just names. Descriptions provide brief explanations of optimizer characteristics.

**Returns:** `If with_description is False`

List of optimizer names as strings (e.g., ['adam', 'adamw', ...])
If with_description is True:
List of tuples of (name, description) (e.g., [('adam', 'Adaptive Moment...'), ...])

List available optimizer names, optionally filtered.

List all registered optimizers, with optional filtering using wildcard patterns.
Optimizers can be filtered using include and exclude patterns, and can optionally
return descriptions with each optimizer name.

Examples:

```python
>>> list_optimizers()
['adam', 'adamw', 'sgd', ...]

>>> list_optimizers(['la*', 'nla*'])  # List lamb & lars
['lamb', 'lambc', 'larc', 'lars', 'nlarc', 'nlars']

>>> list_optimizers('*adam*', exclude_filters=['bnb*', 'fused*'])  # Exclude bnb & apex adam optimizers
['adam', 'adamax', 'adamp', 'adamw', 'nadam', 'nadamw', 'radam']

>>> list_optimizers(with_description=True)  # Get descriptions
[('adabelief', 'Adapts learning rate based on gradient prediction error'),
 ('adadelta', 'torch.optim Adadelta, Adapts learning rates based on running windows of gradients'),
 ('adafactor', 'Memory-efficient implementation of Adam with factored gradients'),
...]
```

#### timm.optim.get_optimizer_class[[timm.optim.get_optimizer_class]]

```python
timm.optim.get_optimizer_class(name: str, bind_defaults: bool = True)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/_optim_factory.py#L1200)

**Parameters:**

name : Name of the optimizer to retrieve (e.g., 'adam', 'sgd')

bind_defaults : If True, returns a partial function with default arguments from OptimInfo bound. If False, returns the raw optimizer class.

**Returns:** `If bind_defaults is False`

The optimizer class (e.g., torch.optim.Adam)
If bind_defaults is True:
A partial function with default arguments bound

**Raises:** ``ValueError``

- ``ValueError`` -- If optimizer name is not found in registry

Get optimizer class by name with option to bind default arguments.

Retrieves the optimizer class or a partial function with default arguments bound.
This allows direct instantiation of optimizers with their default configurations
without going through the full factory.

Examples:

With the registry defaults bound, `sgd` has nesterov momentum enabled:

```python
SGD = get_optimizer_class('sgd')
opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
```

The raw optimizer class:

```python
SGD = get_optimizer_class('sgd', bind_defaults=False)
opt = SGD(model.parameters(), lr=1e-3, momentum=0.9, nesterov=True)
```

#### timm.optim.get_optimizer_info[[timm.optim.get_optimizer_info]]

```python
timm.optim.get_optimizer_info(name: str)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/_optim_factory.py#L1185)

**Parameters:**

name : Name of the optimizer

**Returns:**

OptimInfo configuration

**Raises:** ``ValueError``

- ``ValueError`` -- If optimizer is not found

Get the OptimInfo for an optimizer.

### Parameter group functions[[timm.optim.param_groups_weight_decay]]

#### timm.optim.param_groups_weight_decay[[timm.optim.param_groups_weight_decay]]

```python
timm.optim.param_groups_weight_decay(model: Module, weight_decay: typing.Optional[float] = 1e-05, weight_decay_exclude_1d: bool = True, no_weight_decay_list: typing.Collection[str] = (), fallback_list: typing.Collection[str] = (), fallback_no_weight_decay: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/_param_groups.py#L19)

#### timm.optim.param_groups_layer_decay[[timm.optim.param_groups_layer_decay]]

```python
timm.optim.param_groups_layer_decay(model: Module, weight_decay: float = 0.05, no_weight_decay_list: typing.Collection[str] = (), fallback_list: typing.Collection[str] = (), fallback_no_weight_decay: bool = False, weight_decay_exclude_1d: bool = True, layer_decay: float = 0.75, min_scale: float = 0.0, no_opt_scale: typing.Optional[float] = None, verbose: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/_param_groups.py#L113)

Parameter groups for layer-wise lr decay & weight decay
Based on BEiT: https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L58

#### timm.optim.auto_group_layers[[timm.optim.auto_group_layers]]

```python
timm.optim.auto_group_layers(model, layers_per_group = 12, num_groups = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/_param_groups.py#L84)

### Optimizer Classes[[timm.optim.AdaBelief]]

#### timm.optim.AdaBelief[[timm.optim.AdaBelief]]

```python
timm.optim.AdaBelief(params, lr = 0.001, betas = (0.9, 0.999), eps = 1e-16, weight_decay = 0, amsgrad = False, decoupled_decay = True, fixed_decay = False, rectify = True, degenerated_to_sgd = True, foreach: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adabelief.py#L13)

**Parameters:**

params (iterable) : iterable of parameters to optimize or dicts defining parameter groups

lr (float, optional) : learning rate (default: 1e-3)

betas (Tuple[float, float], optional) : coefficients used for computing running averages of gradient and its square (default: (0.9, 0.999))

eps (float, optional) : term added to the denominator to improve numerical stability (default: 1e-16)

weight_decay (float, optional) : weight decay (L2 penalty) (default: 0)

amsgrad (boolean, optional) : whether to use the AMSGrad variant of this algorithm from the paper `On the Convergence of Adam and Beyond`_ (default: False)

decoupled_decay (boolean, optional) : (default: True) If set as True, then the optimizer uses decoupled weight decay as in AdamW

fixed_decay (boolean, optional) : (default: False) This is used when weight_decouple is set as True. When fixed_decay == True, the weight decay is performed as $W_{new} = W_{old} - W_{old} \times decay$. When fixed_decay == False, the weight decay is performed as $W_{new} = W_{old} - W_{old} \times decay \times lr$. Note that in this case, the weight decay ratio decreases with learning rate (lr).

rectify (boolean, optional) : (default: True) If set as True, then perform the rectified update similar to RAdam

degenerated_to_sgd (boolean, optional) (default --True) If set as True, then perform SGD update when variance of gradient is high

foreach (boolean, optional) : use the foreach (multi-tensor) impl, by default (None) used unless unsupported

Implements AdaBelief algorithm. Modified from Adam in PyTorch

reference: AdaBelief Optimizer, adapting stepsizes by the belief in observed gradients, NeurIPS 2020

For a complete table of recommended hyperparameters, see https://github.com/juntang-zhuang/Adabelief-Optimizer'
For example train/args for EfficientNet see these gists
- link to train_script: https://gist.github.com/juntang-zhuang/0a501dd51c02278d952cf159bc233037
- link to args.yaml: https://gist.github.com/juntang-zhuang/517ce3c27022b908bb93f78e4f786dc3

#### step[[timm.optim.AdaBelief.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adabelief.py#L121)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.Adafactor[[timm.optim.Adafactor]]

```python
timm.optim.Adafactor(params: ParamsT, lr: typing.Optional[float] = None, eps: float = 1e-30, eps_scale: float = 0.001, clip_threshold: float = 1.0, decay_rate: float = -0.8, betas: typing.Optional[typing.Tuple[float, float]] = None, weight_decay: float = 0.0, scale_parameter: bool = True, warmup_init: bool = False, min_dim_size_to_factor: int = 16, caution: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adafactor.py#L22)

Implements Adafactor algorithm.

This implementation is based on: `Adafactor: Adaptive Learning Rates with Sublinear Memory Cost`
(see https://arxiv.org/abs/1804.04235)

Note that this optimizer internally adjusts the learning rate depending on the
*scale_parameter*, *relative_step* and *warmup_init* options.

A manual (external) learning rate schedule is used when `lr` is set (`relative_step` is then False).
Note that in this implementation `scale_parameter` and `warmup_init` only apply to the relative step
learning rate (`lr=None`), unlike fairseq / HF Transformers, the parameter RMS scaling is not applied
to an external learning rate.

Ags:
params: iterable of parameters to optimize or dicts defining parameter groups
lr: external learning rate
eps: regularization constants for square gradient and parameter scale respectively
eps_scale: regularization constants for parameter scale respectively
clip_threshold: threshold of root-mean-square of final gradient update
decay_rate: coefficient used to compute running averages of square gradient
beta1: coefficient used for computing running averages of gradient
weight_decay: weight decay
scale_parameter: if True, relative step learning rate is scaled by root-mean-square of parameter
warmup_init: time-dependent learning rate computation depends on whether warm-up initialization is being used

#### step[[timm.optim.Adafactor.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adafactor.py#L140)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.AdafactorBigVision[[timm.optim.AdafactorBigVision]]

```python
timm.optim.AdafactorBigVision(params: ParamsT, lr: float = 1.0, min_dim_size_to_factor: int = 16, decay_rate: float = 0.8, decay_offset: int = 0, beta2_cap: float = 0.999, momentum: typing.Optional[float] = 0.9, momentum_dtype: typing.Union[str, torch.dtype] = torch.bfloat16, eps: typing.Optional[float] = None, weight_decay: float = 0.0, clipping_threshold: typing.Optional[float] = None, unscaled_wd: bool = False, caution: bool = False, corrected_weight_decay: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adafactor_bv.py#L49)

PyTorch implementation of BigVision's Adafactor variant with both single and multi tensor implementations.

Adapted from https://github.com/google-research/big_vision by Ross Wightman

#### timm.optim.Adahessian[[timm.optim.Adahessian]]

```python
timm.optim.Adahessian(params, lr = 0.1, betas = (0.9, 0.999), eps = 1e-08, weight_decay = 0.0, hessian_power = 1.0, update_each = 1, n_samples = 1, avg_conv_kernel = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adahessian.py#L9)

**Parameters:**

params (iterable) : iterable of parameters to optimize or dicts defining parameter groups

lr (float, optional) : learning rate (default: 0.1)

betas ((float, float), optional) : coefficients used for computing running averages of gradient and the squared hessian trace (default: (0.9, 0.999))

eps (float, optional) : term added to the denominator to improve numerical stability (default: 1e-8)

weight_decay (float, optional) : weight decay (L2 penalty) (default: 0.0)

hessian_power (float, optional) : exponent of the hessian trace (default: 1.0)

update_each (int, optional) : compute the hessian trace approximation only after *this* number of steps (to save time) (default: 1)

n_samples (int, optional) : how many times to sample `z` for the approximation of the hessian trace (default: 1)

Implements the AdaHessian algorithm from "ADAHESSIAN: An Adaptive Second OrderOptimizer for Machine Learning"

#### get_params[[timm.optim.Adahessian.get_params]]

```python
get_params()
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adahessian.py#L74)

Gets all parameters in all param_groups with gradients

#### set_hessian[[timm.optim.Adahessian.set_hessian]]

```python
set_hessian()
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adahessian.py#L90)

Computes the Hutchinson approximation of the hessian trace and accumulates it for each trainable parameter.

#### step[[timm.optim.Adahessian.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adahessian.py#L119)

**Parameters:**

closure (callable, optional) : a closure that reevaluates the model and returns the loss (default -- None)

Performs a single optimization step.

#### zero_hessian[[timm.optim.Adahessian.zero_hessian]]

```python
zero_hessian()
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adahessian.py#L81)

Zeros out the accumulated hessian traces.

#### timm.optim.AdamP[[timm.optim.AdamP]]

```python
timm.optim.AdamP(params, lr = 0.001, betas = (0.9, 0.999), eps = 1e-08, weight_decay = 0, delta = 0.1, wd_ratio = 0.1, nesterov = False, caution = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adamp.py#L64)

#### timm.optim.AdamWLegacy[[timm.optim.AdamWLegacy]]

```python
timm.optim.AdamWLegacy(params: ParamsT, lr: float = 0.001, betas: typing.Tuple[float, float] = (0.9, 0.999), eps: float = 1e-08, weight_decay: float = 0.01, amsgrad: bool = False, caution: bool = False, corrected_weight_decay: bool = False, maximize: bool = False, foreach: typing.Optional[bool] = None, capturable: bool = False, clipping_threshold: typing.Optional[float] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adamw.py#L23)

**Parameters:**

params : iterable of parameters to optimize or dicts defining parameter groups

lr : learning rate

betas : coefficients used for computing running averages of gradient and its square

eps : term added to the denominator to improve numerical stability

weight_decay : weight decay coefficient

amsgrad : whether to use the AMSGrad variant of this algorithm from the paper `On the Convergence of Adam and Beyond`

caution : apply caution when using AdamW

corrected_weight_decay : apply corrected weight decay (lr**2 / max_lr)

maximize : maximize the params based on the objective, instead of minimizing

foreach : whether foreach implementation of optimizer is used. If unspecified by the user (so foreach is None), we will try to use foreach over for-loop implementation on CUDA, since it is faster in general.

capturable : whether this instance is safe to capture in a CUDA graph. Passing True can impair ungraphed performance, so if you don't intend to graph capture this instance, leave it False

clipping_threshold : RMS update clipping threshold (StableAdamW, https://arxiv.org/abs/2304.13013), the update is scaled by 1 / max(1, rms / clipping_threshold) w/ rms the RMS of grad / (sqrt(v_hat) + eps). Damps the update of params w/ a sudden gradient increase relative to their second moment estimate. 1.0 as per the paper, None (default) disables. As in Adafactor, the decoupled weight decay is not clipped (StableAdamW also scales the decay by the clipped lr).

Implements AdamW algorithm.

NOTE: This impl has been deprecated in favour of torch.optim.AdamW and remains as a reference

References:
- Adam: A Method for Stochastic Optimization: https://arxiv.org/abs/1412.6980
- Decoupled Weight Decay Regularization: https://arxiv.org/abs/1711.05101
- On the Convergence of Adam and Beyond: https://openreview.net/forum?id=ryQu7f-RZ

#### step[[timm.optim.AdamWLegacy.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adamw.py#L116)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.Adan[[timm.optim.Adan]]

```python
timm.optim.Adan(params, lr: float = 0.001, betas: typing.Tuple[float, float, float] = (0.98, 0.92, 0.99), eps: float = 1e-08, weight_decay: float = 0.0, no_prox: bool = False, caution: bool = False, foreach: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adan.py#L48)

**Parameters:**

params : Iterable of parameters to optimize or dicts defining parameter groups.

lr : Learning rate.

betas : Coefficients used for first- and second-order moments.

eps : Term added to the denominator to improve numerical stability.

weight_decay : Decoupled weight decay (L2 penalty)

no_prox : How to perform the weight decay

caution : Enable caution from 'Cautious Optimizers'

foreach : If True would use torch._foreach implementation. Faster but uses slightly more memory.

Implements a pytorch variant of Adan.

Adan was proposed in Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models
https://arxiv.org/abs/2208.06677

#### step[[timm.optim.Adan.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adan.py#L119)

Performs a single optimization step.

#### timm.optim.Adopt[[timm.optim.Adopt]]

```python
timm.optim.Adopt(params: ParamsT, lr: typing.Union[float, torch.Tensor] = 0.001, betas: typing.Tuple[float, float] = (0.9, 0.9999), eps: float = 1e-06, clip_exp: typing.Optional[float] = 0.333, weight_decay: float = 0.0, decoupled: bool = False, corrected_weight_decay: bool = False, caution: bool = False, foreach: typing.Optional[bool] = None, maximize: bool = False, capturable: bool = False, differentiable: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adopt.py#L60)

ADOPT: Modified Adam Can Converge with Any β2 with the Optimal Rate: https://arxiv.org/abs/2411.02853

#### step[[timm.optim.Adopt.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/adopt.py#L197)

**Parameters:**

closure (Callable, optional) : A closure that reevaluates the model and returns the loss.

Perform a single optimization step.

#### timm.optim.kron.Kron[[timm.optim.kron.Kron]]

```python
timm.optim.kron.Kron(params: ParamsT, lr: float = 0.001, momentum: float = 0.9, weight_decay: float = 0.0, preconditioner_update_probability: typing.Union[typing.Callable, float, NoneType] = None, max_size_triangular: int = 2048, min_ndim_triangular: int = 2, memory_save_mode: typing.Optional[str] = None, momentum_into_precond_update: bool = True, precond_lr: float = 0.1, precond_init_scale: float = 1.0, mu_dtype: typing.Optional[torch.dtype] = None, precond_dtype: typing.Optional[torch.dtype] = None, decoupled_decay: bool = False, corrected_weight_decay: bool = False, flatten: bool = False, flatten_start_dim: int = 2, flatten_end_dim: int = -1, stochastic_weight_decay: bool = False, deterministic: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/kron.py#L82)

**Parameters:**

params : Iterable of parameters to optimize or dicts defining parameter groups.

lr : Learning rate.

momentum : Momentum parameter.

weight_decay : Weight decay.

preconditioner_update_probability : Probability of updating the preconditioner. If None, defaults to a schedule that anneals from 1.0 to 0.03 by 4000 steps.

max_size_triangular : Max size for dim's preconditioner to be triangular.

min_ndim_triangular : Minimum number of dimensions a layer needs to have triangular preconditioners.

memory_save_mode : 'one_diag', 'smart_one_diag', or 'all_diag', None is default to set all preconditioners to be triangular, 'one_diag' sets the largest or last dim to be diagonal per layer, and 'all_diag' sets all preconditioners to be diagonal.

momentum_into_precond_update : whether to send momentum into preconditioner update instead of raw gradients.

mu_dtype : Dtype of the momentum accumulator.

precond_dtype : Dtype of the preconditioner.

decoupled_decay : AdamW style decoupled weight decay

corrected_weight_decay : apply corrected weight decay when using decoupled_decay (lr**2 / max_lr)

flatten : Flatten dimensions instead of fully relying on expressions for higher rank params

flatten_start_dim : Start of flatten range, defaults to 2. Seems good tradeoff for ConvNets.

flatten_end_dim : End of flatten range, defaults to -1.

stochastic_weight_decay : Enable random modulation of weight decay

deterministic : Deterministic behaviour across save / load (resume). FIXME slow, needs work

Implements PSGD Kron from https://github.com/lixilinx/psgd_torch.

#### timm.optim.Lamb[[timm.optim.Lamb]]

```python
timm.optim.Lamb(params: ParamsT, lr: float = 0.001, bias_correction: bool = True, betas: typing.Tuple[float, float] = (0.9, 0.999), eps: float = 1e-06, weight_decay: float = 0.01, grad_averaging: bool = True, max_grad_norm: typing.Optional[float] = 1.0, trust_clip: bool = False, always_adapt: bool = False, caution: bool = False, decoupled_decay: bool = False, corrected_weight_decay: bool = False, foreach: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/lamb.py#L71)

**Parameters:**

params : Iterable of parameters to optimize or dicts defining parameter groups.

lr : Learning rate

betas : Coefficients used for computing running averages of gradient and its norm.

eps : Term added to the denominator to improve numerical stability.

weight_decay : Weight decay

grad_averaging : Whether apply (1-beta2) to grad when calculating running averages of gradient.

max_grad_norm : Value used to clip global grad norm.

trust_clip : Enable LAMBC trust ratio clipping.

always_adapt : Apply adaptive learning rate to 0.0 weight decay parameter.

caution : Apply caution.

decoupled : apply decoupled weight decay

corrected_weight_decay : apply corrected weight decay (lr**2 / max_lr) when using decoupled_decay

foreach : use the foreach (multi-tensor) impl, by default (None) used unless unsupported

Implements a pure pytorch variant of FuseLAMB (NvLamb variant) optimizer from apex.optimizers.FusedLAMB
reference: https://github.com/NVIDIA/DeepLearningExamples/blob/master/PyTorch/LanguageModeling/Transformer-XL/pytorch/lamb.py

LAMB was proposed in:
- Large Batch Optimization for Deep Learning - Training BERT in 76 minutes:  https://arxiv.org/abs/1904.00962
- On the Convergence of Adam and Beyond: https://openreview.net/forum?id=ryQu7f-RZ

#### step[[timm.optim.Lamb.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/lamb.py#L169)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.LaProp[[timm.optim.LaProp]]

```python
timm.optim.LaProp(params: ParamsT, lr: float = 0.0004, betas: typing.Tuple[float, float] = (0.9, 0.999), eps: float = 1e-15, weight_decay: float = 0.0, caution: bool = False, corrected_weight_decay: bool = False, foreach: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/laprop.py#L32)

**Parameters:**

foreach : use the foreach (multi-tensor) impl, by default (None) used unless unsupported (see laprop())

LaProp Optimizer

Paper: LaProp: Separating Momentum and Adaptivity in Adam, https://arxiv.org/abs/2002.04839

#### step[[timm.optim.LaProp.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/laprop.py#L106)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.Lars[[timm.optim.Lars]]

```python
timm.optim.Lars(params, lr = 1.0, momentum = 0, dampening = 0, weight_decay = 0, nesterov = False, trust_coeff = 0.001, eps = 1e-08, trust_clip = False, always_adapt = False, foreach: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/lars.py#L22)

**Parameters:**

params (iterable) : iterable of parameters to optimize or dicts defining parameter groups.

lr (float, optional) : learning rate (default: 1.0).

momentum (float, optional) : momentum factor (default: 0)

weight_decay (float, optional) : weight decay (L2 penalty) (default: 0)

dampening (float, optional) : dampening for momentum (default: 0)

nesterov (bool, optional) : enables Nesterov momentum (default: False)

trust_coeff (float) : trust coefficient for computing adaptive lr / trust_ratio (default: 0.001)

eps (float) : eps for division denominator (default: 1e-8)

trust_clip (bool) : enable LARC trust ratio clipping (default: False)

always_adapt (bool) : always apply LARS LR adapt, otherwise only when group weight_decay != 0 (default: False)

foreach (bool, optional) : use the foreach (multi-tensor) impl, by default (None) used unless unsupported

LARS for PyTorch

Paper: `Large batch training of Convolutional Networks` - https://arxiv.org/pdf/1708.03888.pdf

#### step[[timm.optim.Lars.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/lars.py#L84)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.Lion[[timm.optim.Lion]]

```python
timm.optim.Lion(params: ParamsT, lr: float = 0.0001, betas: typing.Tuple[float, float] = (0.9, 0.99), weight_decay: float = 0.0, caution: bool = False, corrected_weight_decay: bool = False, maximize: bool = False, foreach: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/lion.py#L34)

Implements Lion algorithm.

#### step[[timm.optim.Lion.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/lion.py#L86)

**Parameters:**

closure : A closure that reevaluates the model and returns the loss.

**Returns:**

the loss.

Performs a single optimization step.

#### timm.optim.Lookahead[[timm.optim.Lookahead]]

```python
timm.optim.Lookahead(base_optimizer, alpha = 0.5, k = 6)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/lookahead.py#L15)

#### timm.optim.MADGRAD[[timm.optim.MADGRAD]]

```python
timm.optim.MADGRAD(params: typing.Any, lr: float = 0.01, momentum: float = 0.9, weight_decay: float = 0, eps: float = 1e-06, decoupled_decay: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/madgrad.py#L24)

**Parameters:**

params (iterable) : Iterable of parameters to optimize or dicts defining parameter groups.

lr (float) : Learning rate (default: 1e-2).

momentum (float) : Momentum value in  the range [0,1) (default: 0.9).

weight_decay (float) : Weight decay, i.e. a L2 penalty (default: 0).

eps (float) : Term added to the denominator outside of the root operation to improve numerical stability. (default: 1e-6).

MADGRAD_: A Momentumized, Adaptive, Dual Averaged Gradient Method for Stochastic
Optimization.

.. _MADGRAD: https://arxiv.org/abs/2101.11075

MADGRAD is a general purpose optimizer that can be used in place of SGD or
Adam may converge faster and generalize better. Currently GPU-only.
Typically, the same learning rate schedule that is used for SGD or Adam may
be used. The overall learning rate is not comparable to either method and
should be determined by a hyper-parameter sweep.

MADGRAD requires less weight decay than other methods, often as little as
zero. Momentum values used for SGD or Adam's beta1 should work here also.

On sparse problems both weight_decay and momentum should be set to 0.

#### step[[timm.optim.MADGRAD.step]]

```python
step(closure: typing.Optional[typing.Callable[[], float]] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/madgrad.py#L90)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.Mars[[timm.optim.Mars]]

```python
timm.optim.Mars(params: ParamsT, lr: float = 0.003, betas: typing.Tuple[float, float] = (0.9, 0.99), eps: float = 1e-08, weight_decay: float = 0.0, gamma: float = 0.025, mars_type: str = 'adamw', optimize_1d: bool = False, lr_1d_factor: float = 1.0, betas_1d: typing.Optional[typing.Tuple[float, float]] = None, caution: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/mars.py#L90)

MARS Optimizer

Paper: MARS: Unleashing the Power of Variance Reduction for Training Large Models
https://arxiv.org/abs/2411.10438

#### step[[timm.optim.Mars.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/mars.py#L140)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.Muon[[timm.optim.Muon]]

```python
timm.optim.Muon(params: ParamsT, lr: float = 0.02, weight_decay: float = 0, momentum: float = 0.95, nesterov: bool = False, ns_steps: int = 5, ns_coefficients: typing.Union[str, typing.Tuple[float, float, float], typing.List[typing.Tuple[float, float, float]]] = 'quintic', eps: float = 1e-07, safety_factor: float = 1.0, adjust_lr_fn: typing.Optional[str] = 'match_rms_adamw', conv_mode: str = 'flatten', normalize_spatial: bool = True, adamw_lr: typing.Optional[float] = None, fallback_lr_scale: float = 1.0, betas: typing.Tuple[float, float] = (0.9, 0.95), algo: str = 'muon', scale_eps: bool = False, capturable: bool = False, verbose: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/muon.py#L654)

Muon - MomentUm Orthogonalized by Newton-schulz

Combines Muon for 2D+ parameters (weight matrices) with AdamW for 1D parameters (biases, norms) and
parameter groups with 'use_fallback=True' set (or 'use_muon=False' for compatibility).

Supports two algorithms:
- "muon": Standard Muon algorithm with momentum + orthogonalization
- "adamuon": AdaMuon algorithm that adds element-wise second moment estimation
  to orthogonalized directions for Adam-like adaptive scaling

#### step[[timm.optim.Muon.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/muon.py#L798)

Performs a single optimization step.

#### timm.optim.NAdamLegacy[[timm.optim.NAdamLegacy]]

```python
timm.optim.NAdamLegacy(params, lr = 0.002, betas = (0.9, 0.999), eps = 1e-08, weight_decay = 0, schedule_decay = 0.004)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/nadam.py#L7)

**Parameters:**

params (iterable) : iterable of parameters to optimize or dicts defining parameter groups

lr (float, optional) : learning rate (default: 2e-3)

betas (Tuple[float, float], optional) : coefficients used for computing running averages of gradient and its square

eps (float, optional) : term added to the denominator to improve numerical stability (default: 1e-8)

weight_decay (float, optional) : weight decay (L2 penalty) (default: 0)

schedule_decay (float, optional) : momentum schedule decay (default: 4e-3)

Implements Nadam algorithm (a variant of Adam based on Nesterov momentum).

NOTE: This impl has been deprecated in favour of torch.optim.NAdam and remains as a reference

It has been proposed in `Incorporating Nesterov Momentum into Adam`__.

__ http://cs229.stanford.edu/proj2015/054_report.pdf
__ http://www.cs.toronto.edu/~fritz/absps/momentum.pdf

Originally taken from: https://github.com/pytorch/pytorch/pull/1408
NOTE: Has potential issues but does work well on some problems.

#### step[[timm.optim.NAdamLegacy.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/nadam.py#L52)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.NAdamW[[timm.optim.NAdamW]]

```python
timm.optim.NAdamW(params: ParamsT, lr: float = 0.001, betas: typing.Tuple[float, float] = (0.9, 0.999), eps: float = 1e-08, weight_decay: float = 0.01, caution: bool = False, corrected_weight_decay: bool = False, maximize: bool = False, foreach: typing.Optional[bool] = None, capturable: bool = False, clipping_threshold: typing.Optional[float] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/nadamw.py#L25)

**Parameters:**

params : iterable of parameters to optimize or dicts defining parameter groups

lr : learning rate

betas : coefficients used for computing running averages of gradient and its square

eps : term added to the denominator to improve numerical stability

weight_decay : weight decay coefficient

caution : enable caution

corrected_weight_decay : apply corrected weight decay (lr**2 / max_lr)

maximize : maximize the params based on the objective, instead of minimizing

foreach : whether foreach implementation of optimizer is used. If unspecified (None), the foreach implementation is used on CUDA (devices w/ foreach kernels) since it is faster in general.

capturable : whether this instance is safe to capture in a CUDA graph

clipping_threshold : RMS update clipping threshold (StableAdamW, https://arxiv.org/abs/2304.13013), the update is scaled by 1 / max(1, rms / clipping_threshold) w/ rms the RMS of grad / (sqrt(v_hat) + eps). Damps the update of params w/ a sudden gradient increase relative to their second moment estimate. 1.0 as per the paper, None (default) disables. As in Adafactor, the decoupled weight decay is not clipped (StableAdamW also scales the decay by the clipped lr).

Implements NAdamW algorithm.

See Table 1 in https://arxiv.org/abs/1910.05446 for the implementation of
the NAdam algorithm (there is also a comment in the code which highlights
the only difference of NAdamW and AdamW).

For further details regarding the algorithm we refer to
- Decoupled Weight Decay Regularization: https://arxiv.org/abs/1711.05101
- On the Convergence of Adam and Beyond: https://openreview.net/forum?id=ryQu7f-RZ

#### step[[timm.optim.NAdamW.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/nadamw.py#L113)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.NvNovoGrad[[timm.optim.NvNovoGrad]]

```python
timm.optim.NvNovoGrad(params, lr = 0.001, betas = (0.95, 0.98), eps = 1e-08, weight_decay = 0, grad_averaging = False, amsgrad = False, decoupled_decay = False, corrected_weight_decay = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/nvnovograd.py#L17)

**Parameters:**

params (iterable) : iterable of parameters to optimize or dicts defining parameter groups

lr (float, optional) : learning rate (default: 1e-3)

betas (Tuple[float, float], optional) : coefficients used for computing running averages of gradient and its square (default: (0.95, 0.98))

eps (float, optional) : term added to the denominator to improve numerical stability (default: 1e-8)

weight_decay (float, optional) : weight decay (L2 penalty) (default: 0)

grad_averaging : gradient averaging

amsgrad (boolean, optional) : whether to use the AMSGrad variant of this algorithm from the paper `On the Convergence of Adam and Beyond`_ (default: False)

decoupled_decay : apply weight decay directly to the weights (lr * weight_decay per step) instead of adding it to the normalized gradient before the momentum update (as per the paper)

corrected_weight_decay : apply corrected weight decay (lr**2 / max_lr) when decoupled_decay is True

Implements Novograd algorithm.

#### step[[timm.optim.NvNovoGrad.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/nvnovograd.py#L90)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model

and returns the loss. --

Performs a single optimization step.

#### timm.optim.RAdamLegacy[[timm.optim.RAdamLegacy]]

```python
timm.optim.RAdamLegacy(params, lr = 0.001, betas = (0.9, 0.999), eps = 1e-08, weight_decay = 0)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/radam.py#L16)

PyTorch RAdam optimizer

NOTE: This impl has been deprecated in favour of torch.optim.AdamW and remains as a reference

#### timm.optim.RMSpropTF[[timm.optim.RMSpropTF]]

```python
timm.optim.RMSpropTF(params: ParamsT, lr: float = 0.01, alpha: float = 0.9, eps: float = 1e-10, weight_decay: float = 0, momentum: float = 0.0, centered: bool = False, decoupled_decay: bool = False, corrected_weight_decay: bool = False, lr_in_momentum: bool = True, caution: bool = False, foreach: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/rmsprop_tf.py#L27)

**Parameters:**

params : iterable of parameters to optimize or dicts defining parameter groups

lr : learning rate

momentum : momentum factor

alpha : smoothing (decay) constant

eps : term added to the denominator to improve numerical stability

centered : if `True`, compute the centered RMSProp, the gradient is normalized by an estimation of its variance

weight_decay : weight decay (L2 penalty) (default: 0)

decoupled_decay : decoupled weight decay as per https://arxiv.org/abs/1711.05101

corrected_weight_decay : apply corrected weight decay (lr**2 / max_lr) when decoupled_decay is True

lr_in_momentum : learning rate scaling is included in the momentum buffer update as per defaults in Tensorflow

caution : apply caution

foreach : use the foreach (multi-tensor) impl, by default (None) used unless unsupported (see rmsprop_tf())

Implements RMSprop algorithm (TensorFlow style epsilon)

NOTE: This is a direct cut-and-paste of PyTorch RMSprop with eps applied before sqrt
and a few other modifications to closer match Tensorflow for matching hyper-params.

Noteworthy changes include:
1. Epsilon applied inside square-root
2. square_avg initialized to ones
3. LR scaling of update accumulated in momentum buffer

Proposed by G. Hinton in his
[course](http://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf).

The centered version first appears in [Generating Sequences
With Recurrent Neural Networks](https://arxiv.org/pdf/1308.0850v5.pdf).

#### step[[timm.optim.RMSpropTF.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/rmsprop_tf.py#L112)

**Parameters:**

closure (callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

#### timm.optim.SGDP[[timm.optim.SGDP]]

```python
timm.optim.SGDP(params, lr = torch.optim.optimizer.required, momentum = 0, dampening = 0, weight_decay = 0, nesterov = False, eps = 1e-08, delta = 0.1, wd_ratio = 0.1, caution = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/sgdp.py#L22)

#### timm.optim.SGDW[[timm.optim.SGDW]]

```python
timm.optim.SGDW(params: ParamsT, lr: float = 0.001, momentum: float = 0.0, dampening: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False, caution: bool = False, corrected_weight_decay: bool = False, maximize: bool = False, foreach: typing.Optional[bool] = None, differentiable: bool = False)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/sgdw.py#L26)

#### step[[timm.optim.SGDW.step]]

```python
step(closure = None)
```

[Source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/optim/sgdw.py#L98)

**Parameters:**

closure (Callable, optional) : A closure that reevaluates the model and returns the loss.

Performs a single optimization step.

### Learning Rate Schedulers
https://huggingface.co/docs/timm/v1.0.32/reference/schedulers.md
