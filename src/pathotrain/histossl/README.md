# pathotrain - histossl

> [!WARNING]
> For research use only. Not a medical device.

Self-supervised learning on pathology tiles: continued pretraining of Midnight
(teacher_jepa, dinov2, lejepa) and LeJEPA from scratch. Needs the `histossl` extra
for LoRA:

```bash
pip install "pathotrain[histossl]"   # peft
```

```python
import functools

import torch
from pathotrain.histossl import apply_adaptation, block_mask, build_backbone, param_groups, tokens

backbone = build_backbone("pretrained", id="midnight-12k")  # or ("scratch", arch="vit_b14")
model = apply_adaptation(backbone, "lora", rank=16)  # or "full", "frozen", "last_n" (n=4)
optimizer = torch.optim.AdamW(param_groups(model, lr=1e-4, weight_decay=0.05, layer_decay=0.9))
cls, patches = tokens(model, images, mask)  # (B, 1536), (B, 256, 1536) at 224 px
with model.disable_adapter():  # LoRA off: the frozen base model
    target = tokens(model, images)[1]
mask_fn = functools.partial(block_mask, ratio=(0.1, 0.5))  # for MultiCropTransform(mask=...)
```

- `build_backbone`: `pretrained` loads a `pathotrain.pathofm` model at its pinned
  revision; `scratch` builds `vit_s14`, `vit_b14`, `vit_l14` (patch 14, as
  Midnight: 224 px is a 16 x 16 grid) or `vit_s16`, `vit_b16` (patch 16: 14 x 14).
  With patch 16, crop sizes must be multiples of 16 (e.g. 96 px local crops, not
  98). Gradient checkpointing is on by default
  (non-reentrant, so LoRA adapters on a frozen trunk still get gradients).
  `dtype` (`float32`, `bfloat16`, `float16`) stores the weights; `bfloat16`
  halves a frozen trunk under LoRA (adapters stay `float32`). Weights that train
  (`full`, `last_n`) should stay `float32`; the config warns otherwise.
- `preprocessing(model)`: the `input_size` and `mean` / `std` (on `[0, 1]`
  pixels) the backbone expects, stored on its config by `build_backbone`
  (`input_size=`, the training `crops.global_size` in a run). It survives LoRA
  wrapping and export, so an exported model says how to prepare its tiles.
- `tokens(model, x, mask)`: final CLS and patch tokens; masked patches take the
  model's `mask_token` (Dinov2's `bool_masked_pos`).
- `apply_adaptation`: LoRA by default on every linear layer of every block:
  `q_proj`, `k_proj`, `v_proj`, `o_proj` and, for Midnight's SwiGLU MLP,
  `gate_proj`, `up_proj`, `down_proj` (`fc1`, `fc2` for a plain MLP, as the
  from-scratch ViTs have). `targets: [...]` picks fewer; targets the model lacks
  are an error, and checkpoints record the layers adapted. `alpha` defaults to
  the rank. `dora: true` makes the adapters DoRA (also in `segmentation`,
  `cellseg`, `pathoclip` and `pathovlm` adaptation configs). DoRA training
  steps take about twice as long as LoRA's and use more memory (on an RTX
  5090, bf16, gradient checkpointing, rank 16: 2-2.3x the step time, 10-45%
  more peak memory, ViT-S to ViT-g), because peft recomputes the weight norms
  in every forward pass, and checkpointing runs that pass again. Merged exports
  run as fast as LoRA's.
- `param_groups`: AdamW groups over trainable weights, no weight decay on
  biases, norms, LayerScale and the CLS / mask / position tokens; optional
  layer-wise learning-rate decay.
- `block_mask` / `random_mask`: exactly `ratio` of the patches; `block_mask`
  masks rectangles (BEiT / iBOT style) and, with `p < 1`, leaves some views
  unmasked.

On one RTX 5090, a masked student plus an adapter-off teacher pass of
Midnight-12k with LoRA rank 16 at batch 64 (224 px, bf16):

| LoRA targets | trained weights | step | peak memory |
|---|---|---|---|
| all 7 per block (default) | 18.7M of 1.14B | 1.45 s | 10.4 GiB |
| all 7, trunk in `bfloat16` | 18.7M | 1.43 s | 6.4 GiB |
| `q_proj`, `v_proj` | 3.9M | 1.13 s | 9.6 GiB |

## Training: teacher_jepa

```bash
python -m pathotrain.histossl.train config.yaml   # start from configs/teacher_jepa.example.yaml
python -m pathotrain.histossl.train config.yaml --resume runs/jepa01/checkpoints/last.ckpt
python -m pathotrain.histossl.eval.linear_probe runs/jepa01/checkpoints/best.ckpt \
    --train mhist/train.csv --test mhist/test.csv
```

The student (Midnight with LoRA, or its last N blocks) sees each tile with
40-60% of its patches block-masked; a small transformer predictor maps the
student's tokens to the frozen teacher's final patch tokens. With LoRA the
teacher is the student with its adapters off, so Midnight is held once.

- Loss: `masked_weight * masked + visible_weight * visible` (both 1.0 by
  default), each smooth L1 against the teacher's tokens layer-normalised per
  token, averaged over its own patches. The masked term makes the student infer
  hidden patches from context; the visible term keeps its features near
  Midnight's. `visible_weight: 0` is the masked-only objective.
- Logged per step: `train/masked_loss`, `train/visible_loss` and the cosine
  similarity of prediction and target, `train/masked_cosine` and
  `train/visible_cosine` (1 when the student matches the teacher).

- The config is checked before anything loads: unknown keys, and combinations
  a method cannot run (LoRA from scratch, an EMA teacher for teacher_jepa or
  LeJEPA, masking missing, patch sizes, FSDP, ...), fail together in one error.
- Validation reports `val/loss` on `data.val` (masks fixed per batch). With an
  `eval` section, every `eval.every` validations also run the linear probe and
  kNN, and `best.ckpt` follows `probe/balanced_acc`; otherwise `val/loss`.
- Both checkpoints store the config and a `provenance` entry: backbone and
  revision, init, normalisation, input size, adaptation (LoRA rank and targets,
  or N), method, git commit (`-dirty` with uncommitted changes) and pathotrain
  version.
- `load_backbone(ckpt)` returns the trained encoder as a plain `Dinov2Model`
  (LoRA merged), e.g. for the probe or `pathotrain.segmentation`.
- `data.samples_per_epoch` draws that many tiles per epoch (with replacement);
  `data.val.max_tiles` caps validation to evenly spaced tiles.
- `color` in a slide split sets ICC conversion and Macenko stain normalisation, both off
  by default; see [Colour](../segmentation/README.md#colour) in the segmentation README
  for the options. It is read per split (a shared `data.color` is ignored), so the
  example configs define it under `train` and reuse it in `val`:

  ```yaml
  data:
    train:
      slides: [data/train/slides]
      color: &color {icc: true, stain_normalization: null}
    val:
      slides: [data/val/slides]
      color: *color
  ```

  `eval` tiles are read from disk and never converted.

## Training: dinov2

```bash
python -m pathotrain.histossl.train config.yaml   # start from configs/dinov2.example.yaml
```

Continued DINOv2 pretraining (Oquab et al. 2023) of Midnight: an EMA teacher
sees the 2 global crops of each tile, the student those (iBOT-masked) and 8
local crops. Losses, weighted as DINOv2: DINO (CLS prototype scores of every
view against the teacher's of each other global view), iBOT (patch scores at
masked patches) and KoLeo (spread of the global CLS tokens). Teacher targets
are Sinkhorn-Knopp centred. The head, centring and KoLeo are adapted from
facebookresearch/dinov2 (Apache-2.0).

- KoLeo or KDE: `kde_weight` adds Midnight's KDE entropy term (a von
  Mises-Fisher kernel, kappa 5, over the global CLS tokens; adapted from
  MedARC-AI/OpenMidnight, Apache-2.0), usually with `koleo_weight: 0`. Either is
  computed per global view and summed over views, as DINOv2 does.
- `ibot_head: {bottleneck_dim: 256}` (with `separate_ibot_head: true`) gives
  the iBOT head its own head params.
- `configs/dinov2_openmidnight.example.yaml` is OpenMidnight's recipe on
  `openmidnight-1.1` with LoRA: KDE 0.05 and no KoLeo, 131072 prototypes in
  both heads (DINO bottleneck 384, iBOT 256), iBOT mask ratio 0.1-0.45.
  Batch 64 reserves 25.6 GiB (bf16 trunk). OpenMidnight fine-tunes every
  weight on 8 GPUs at 2e-4 x sqrt(batch / 1024) and stops early because longer
  runs hurt; here LoRA keeps 1e-4, and `best.ckpt` is chosen by the probe.

- Midnight has no DINO heads, so they start from scratch: their last layer is
  held for `freeze_last_layer_epochs` (1), and `head_warmup_epochs` can train
  the heads alone first.
- Schedules: teacher momentum cosine 0.994 -> 1, teacher temperature 0.04 ->
  0.07 over `teacher_temp_warmup_epochs`, weight decay cosine 0.04 -> 0.2. The
  step count is saved with the teacher, so they resume where they stopped.
- The EMA covers the trained weights (LoRA adapters or last blocks, and the
  heads). The probe and `load_backbone` use the teacher, which DINOv2 evaluates
  and releases.
- Validation's `val/loss` uses each tile and its mirror image as the two global
  views, with fixed masks.

## Training: lejepa

```bash
python -m pathotrain.histossl.train config.yaml   # start from configs/lejepa.example.yaml
```

LeJEPA (Balestriero & LeCun 2025): one network, no teacher, EMA or
stop-gradient. From scratch on a ViT-B/14 as in the paper, or on top of
Midnight (`backbone: {init: pretrained, id: midnight-12k}` with LoRA or
`last_n`), which needs far fewer steps to be useful; no official LeJEPA weights
are released. Written from the paper; the reference code is CC-BY-NC and none
of it is used.

- Prediction: every view's projected CLS embedding moves toward the mean of the
  tile's global views (squared distance), over 2 global and 6 local crops.
- SIGReg: each view's embeddings, projected on `slices` (1024) random unit
  directions, are scored against N(0, 1) by the Epps-Pulley statistic (the
  characteristic functions' squared distance weighted by `exp(-t^2 / 2)`,
  trapezoid rule on `knots` (17) points over `[-t_max, t_max]` (5), times the
  batch size). Directions are redrawn each step from the step number, the same
  on every rank, and saved with the weights for resume.
- Loss: `(1 - lamb) * prediction + lamb * sigreg`, `lamb` 0.05.
- The integration range, knots and batch-size scaling were taken from the paper
  without its code; `t_max`, `knots`, `slices` and `lamb` are settings, so tune
  them if a run disagrees.
- The projector's BatchNorm is per GPU under DDP (no SyncBatchNorm).

## Export

```bash
python -m pathotrain.histossl.export runs/jepa01/checkpoints/best.ckpt exported/jepa01
```

Writes the encoder as a plain Hugging Face model, LoRA merged into its weights
(the EMA teacher for dinov2, the student otherwise): `config.json`,
`model.safetensors` and `pathotrain.json` with the checkpoint's provenance,
epoch, step, monitored metric and experiment config. It loads with transformers
alone, e.g. for `pathotrain.segmentation` or another library:

```python
from transformers import Dinov2Model

encoder = Dinov2Model.from_pretrained("exported/jepa01")
```

Prepare tiles as the model's own config says (`config.preprocessing`, read with
`preprocessing(encoder)`: input size and mean / std on `[0, 1]` pixels; the same
values are in `pathotrain.json`). The probe takes the folder directly:
`python -m pathotrain.histossl.eval.linear_probe exported/jepa01 --train ... --test ...`. In Python,
`merge_and_export(model, path, metadata)` does the same for any (LoRA) model and
leaves the model's adapters in place.

## Linear probe and kNN

Score a backbone's frozen tile embeddings (CLS + mean patch token) on a
labelled tile set, as class folders or `path,label` CSVs:

```bash
python -m pathotrain.histossl.eval.linear_probe midnight-12k \
    --train mhist/train.csv --test mhist/test.csv
```

- Linear probe: logistic regression on standardised features (L-BFGS). Its L2
  strength is picked by balanced accuracy on a stratified 20% of train, then
  refit on all of train and scored on test.
- kNN: 20 nearest train tiles by cosine similarity, votes weighted by
  `exp(similarity / 0.07)`.
- Metrics under `probe/` and `knn/`: `acc`, `balanced_acc`, `macro_f1`, `auroc`.
  In Python: `evaluate_features(model, train, test, num_classes)`.

Baselines on [MHIST](https://bmirds.github.io/MHIST/) (colorectal polyps, HP vs
SSA, 224 px; 2175 train / 977 test tiles, official split):

| Backbone | probe bal. acc | probe AUROC | kNN bal. acc | kNN AUROC |
|---|---|---|---|---|
| midnight-12k | 0.806 | 0.906 | 0.723 | 0.821 |
| spectra-midnight-12k | 0.801 | 0.903 | 0.753 | 0.853 |
| openmidnight-1.1 | 0.821 | 0.915 | 0.763 | 0.867 |

MHIST ships one CSV for both splits (`Image Name`, `Majority Vote Label`,
`Partition`); split it into `train.csv` and `test.csv` with `path,label`
columns first. A self-supervised run should beat the first row to have helped.

## Dense probe

The tile embedding (CLS + mean patch) can hide drift in the patch tokens, so a
dense probe checks them directly: a linear classifier per patch token on frozen
features, scored by mIoU.

```bash
python -m pathotrain.histossl.eval.dense_probe midnight-12k \
    --train tiles224/train --test tiles224/val
```

- Data: folders written by `pathotrain.dataloader.export_segmentation_tiles`,
  tiles a multiple of the patch size (224 px), not resized.
- Each patch token is labelled with the majority class of its 14 x 14 pixels;
  pixels outside the ROI (255) do not vote, and a patch with under half its
  pixels labelled is skipped.
- Logistic regression (L-BFGS) on standardised tokens of `--max-tiles` (1000)
  evenly spaced train tiles; L2 picked by mIoU on 20% of the train tiles, then
  scored on every test tile.
- Metrics under `dense/`: `miou` (over the classes present in test), `acc`,
  `iou_<class>`. In Python: `pathotrain.histossl.eval.dense_probe.evaluate_dense`.
- During training: `eval.dense_train` and `eval.dense_test` add it to the
  probe; `checkpoint.monitor` may be a `dense/` metric.

Baselines on a breast cancer tissue segmentation set (224 px at 0.5 µm/px, tiles at least
80% annotated; 97 train / 25 test slides, 7891 / 2076 tiles), exported with
`class_map` 1 invasive tumour, 2 tumour-associated stroma, 3 in-situ tumour,
4 healthy glands, 5 necrosis, 6 inflamed stroma, 7 rest (0: unannotated
background), `roi_class: roi`, `object_mask_overlap: 0.8`:

| Backbone | mIoU | patch acc |
|---|---|---|
| midnight-12k | 0.432 | 0.720 |
| openmidnight-1.1 | 0.437 | 0.740 |

mIoU is noisy here: healthy glands are 0.04% of test pixels and background
0.3%, and both score low. Patch accuracy and the IoU of the large classes are
steadier for comparing runs.

## Tests

```bash
uv run pytest packages/pathotrain/tests/test_histossl.py packages/pathotrain/tests/test_histossl_train.py
```
