# pathotrain - segmentation

## Supported architectures

`build_model(name, num_classes, in_channels=3, **kwargs)` returns a plain
`nn.Module` that outputs `(B, num_classes, H, W)` logits. Extra keyword
arguments go to the library's own builder.

| `name` | Architecture | Library | Notes |
|---|---|---|---|
| `smp:unet` | U-Net | SMP | |
| `smp:unetplusplus` | U-Net++ | SMP | |
| `smp:manet` | MA-Net | SMP | |
| `smp:linknet` | LinkNet | SMP | |
| `smp:fpn` | FPN | SMP | |
| `smp:pspnet` | PSPNet | SMP | |
| `smp:pan` | PAN | SMP | |
| `smp:deeplabv3` | DeepLabV3 | SMP | |
| `smp:deeplabv3plus` | DeepLabV3+ | SMP | |
| `smp:upernet` | UPerNet | SMP | |
| `smp:segformer` | SegFormer | SMP | |
| `smp:dpt` | DPT | SMP | timm ViT encoders only (`encoder_name="tu-..."`) |
| `nnunet:plain` | nnU-Net U-Net (2D) | dynamic_network_architectures | no pretrained weights |
| `nnunet:resenc` | nnU-Net ResEnc U-Net (2D) | dynamic_network_architectures | no pretrained weights |

- **SMP models** take `encoder_name` (default `resnet34`, see the
  [SMP encoder list](https://smp.readthedocs.io/en/latest/encoders.html), or
  any timm model as `tu-<name>`) and `encoder_weights` (default `"imagenet"`,
  `None` for random initialisation). ImageNet weights match the default
  normalisation in `train_transform` / `eval_transform`.
- **timm backbones:** timm comes with SMP, so any timm model with feature
  maps can be the encoder. Prefix its name with `tu-`. Find names with
  `timm.list_models("convnext*", pretrained=True)`.

  ```python
  # ConvNeXt-Tiny encoder; "imagenet" loads timm's default pretrained weights.
  build_model("smp:unet", num_classes=6, encoder_name="tu-convnext_tiny", encoder_weights="imagenet")
  build_model("smp:fpn", num_classes=6, encoder_name="tu-efficientnet_b3", encoder_weights="imagenet")

  # DPT needs a ViT encoder. dynamic_img_size=True lets a 224-pretrained ViT
  # take 512 px tiles (without it, any size other than 224 raises).
  build_model(
      "smp:dpt",
      num_classes=6,
      encoder_name="tu-vit_small_patch16_224",
      encoder_weights="imagenet",
      dynamic_img_size=True,
  )
  ```

  Use the normalisation the backbone was trained with. ImageNet mean/std is
  the default in `train_transform`; pass `mean=` / `std=` for other backbones
  (CLIP-pretrained ones, for example).
- **nnU-Net models** build only the network, not the nnU-Net pipeline. They take
  `n_stages` (default 7), `base_features` (32) and `max_features` (512). The
  tile side must be divisible by `2 ** (n_stages - 1)`, which is 64 by default.
  Deep supervision is off.

## Pathology foundation-model encoders

Two open foundation models from `pathotrain.pathofm` can serve as the encoder
of any SMP decoder except DPT (SMP restricts DPT to timm encoders). Both are
MIT licensed and not gated, so no Hugging Face login is needed.

| `encoder_name` | Weights | Notes |
|---|---|---|
| `midnight-12k` | [kaiko-ai/midnight](https://huggingface.co/kaiko-ai/midnight) | DINOv2 ViT-g/14, 1.1B parameters, 1536-dim tokens |
| `spectra-midnight-12k` | [medarc/Midnight-12k-SPECTRA](https://huggingface.co/medarc/Midnight-12k-SPECTRA) | the same network, tuned for robustness to scanner, stain and centre |
| `sam3` | [facebook/sam3](https://huggingface.co/facebook/sam3) | SAM 3's image encoder, ViT-L/14, 446M parameters, 1024-dim tokens. Gated, SAM License (see the [pathofm README](../pathofm/README.md#sam-3-dense-backbone-gated)); mean = std = 0.5 |

`encoder_kwargs` configures the encoder: `layers`, `channels`, `freeze` and
`adaptation`. The backbone is frozen by default; see
[Freeze or fine-tune the encoder](#freeze-or-fine-tune-the-encoder) to train all or
part of it.

```python
from pathotrain.dataloader.augmentation import eval_transform, train_transform
from pathotrain.pathofm import MIDNIGHT_MEAN, MIDNIGHT_STD
from pathotrain.segmentation import build_model

model = build_model("smp:unet", num_classes=6, encoder_name="midnight-12k")
model = build_model(
    "smp:upernet",
    num_classes=6,
    encoder_name="spectra-midnight-12k",
    encoder_kwargs={"freeze": False, "layers": (10, 20, 30, 40)},
)

# Midnight normalises with mean = std = 0.5, not ImageNet statistics.
train_tf = train_transform(mean=MIDNIGHT_MEAN, std=MIDNIGHT_STD)
val_tf = eval_transform(mean=MIDNIGHT_MEAN, std=MIDNIGHT_STD)
```

**Classification vs segmentation embedding.** The model card defines two different outputs:

- **Classification embedding** (`pathofm.classification_embedding`): the CLS
  token concatenated with the mean patch token, `(B, 3072)`. It is one vector
  per tile, with no spatial information.
- **Segmentation embedding** (`pathofm.segmentation_embedding`): the
  last-layer patch tokens after the final LayerNorm, reshaped to
  `(B, 1536, H/14, W/14)` (16 × 16 for a 224 px tile).

The encoder (`ViTPyramidEncoder`) builds on the segmentation embedding. SMP
decoders need features at strides 4, 8, 16 and 32, so it takes the patch
tokens of four layers (by default 10, 20, 30 and 40 of 40), applies the final
LayerNorm to each, and resamples them DPT-style:

- the layer-10 tokens are upsampled to stride 4;
- the layer-20 tokens are upsampled to stride 8;
- the layer-30 tokens stay at stride 16;
- the layer-40 tokens are downsampled to stride 32.

The layer-40 feature is exactly the card's segmentation embedding. Use
`layers=(40, 40, 40, 40)` to build every scale from it alone.

Notes:
- **Tile size:** the tile is resized so that the token grid is H/16 × W/16
  (512 px is fed as 448 px), which lines the grid up with stride 16. The tile
  side must be divisible by 32.
- **`freeze=True` (default):** the backbone is fixed and runs without
  gradients, so only the resampling and the decoder train. Checkpoints still
  include the full backbone (about 4.5 GB in fp32).
- **`freeze=False`:** fine-tunes all 1.1B parameters. Enable
  `model.encoder.backbone.gradient_checkpointing_enable()` and expect several
  times the memory.
- **Other ViTs:** `encoder_name` also accepts a loaded ViT module with the
  transformers interface (e.g. any `Dinov2Model`).

## Training

`pathotrain.engine` is a training loop on [Lightning Fabric](https://lightning.ai/docs/fabric/)
that knows nothing about the task: a `Task` gives it the loss, metrics and
optimizer. Fabric handles devices, DDP/FSDP and mixed precision.
`pathotrain.segmentation` builds the networks (SMP or nnU-Net architectures)
and the `SegmentationTask`.

```python
from lightning_fabric import seed_everything
from torch.utils.data import DataLoader

from pathotrain.engine import EarlyStopping, MLflowLogger, ModelCheckpoint, Trainer, TrainerConfig
from pathotrain.segmentation import SegmentationTask, build_model

seed_everything(0, workers=True)
model = build_model("smp:unet", num_classes=6, encoder_name="resnet34", encoder_weights="imagenet")
# or build_model("nnunet:resenc", num_classes=6)  # nnU-Net 2D network, trained from scratch
task = SegmentationTask(model, num_classes=6, lr=1e-3)

trainer = Trainer(
    TrainerConfig(max_epochs=50, precision="bf16-mixed", strategy="ddp", devices=4),
    callbacks=[ModelCheckpoint("checkpoints"), EarlyStopping(patience=10)],
    loggers=[MLflowLogger(experiment="segmentation")],
)
metrics = trainer.fit(
    task,
    DataLoader(train, batch_size=16, shuffle=True, num_workers=8),
    DataLoader(val, batch_size=16, num_workers=8),
)
```

- `val/loss`, `val/miou`, `val/miou_fg` (the mean without background, class 0) and
  `val/iou_<class>` are logged after every epoch. Pixels set to
  255 (outside the ROI, or uncovered by augmentation) are excluded from both
  the loss and the metrics.
- Model selection: `ModelCheckpoint` keeps `best.ckpt` by `val/miou` (higher
  is better), and `EarlyStopping` and `OptunaPruning` watch the same metric. Pass
  `monitor=` (and `mode="min"` for losses) to change it, e.g.
  `ModelCheckpoint("checkpoints", monitor="val/iou_tumor")`. `OptunaPruning`
  has no `mode`; it takes the direction from the study (`sweep(direction=...)`).
- `TrainerConfig(val_every=5)` validates every 5 epochs and after the last one
  (for slow validation); the callbacks skip validations without their
  `monitor`, and `ModelCheckpoint` warns at the end if it never saw it.
- `ModelCheckpoint(..., extra={"provenance": {...}})` stores more entries in
  both checkpoints beside `config` (e.g. a git commit, which may differ on
  resume while the config may not).
- MLflow writes to `MLFLOW_TRACKING_URI`, e.g. `sqlite:///mlflow.db`. Browse it with
  `mlflow ui --backend-store-uri sqlite:///mlflow.db`. From a config, set
  `mlflow_db: ~/project/mlflow.db` instead: every run then logs to that one
  file (artifacts in `mlruns/` beside it), wherever it is launched from; browse
  with `mlflow ui --backend-store-uri sqlite:///$HOME/project/mlflow.db`.

### Freeze or fine-tune the encoder

For `smp:` models, `model.encoder_kwargs` sets which encoder weights train (nnU-Net has no
pretrained encoder and does not take it):

| `encoder_kwargs` | What trains in the encoder | Encoders |
|---|---|---|
| `{freeze: true}` | nothing; a CNN's BatchNorm statistics stay fixed too | all; default for foundation models |
| `{freeze: false}` | everything | all; default for SMP's own encoders (e.g. `resnet34`) |
| `{adaptation: {type: last_n, n: 4}}` | the last 4 blocks and the final LayerNorm (SAM 3 has none) | foundation models |
| `{adaptation: {type: lora, rank: 8}}` | LoRA adapters on every linear layer of the blocks, or only on `targets: [q_proj, v_proj]`; needs peft | foundation models |

- `adaptation` overrides `freeze`; its types `full` and `frozen` equal `freeze: false` and
  `freeze: true`.
- The decoder always trains, and so do the layers that resample a foundation model's tokens.
- For SMP's own encoders, any `encoder_kwargs` key other than `freeze` is an error.
- Training from a config logs how many parameters train, e.g.
  `trainable parameters: backbone 0 of 11,176,512, decoder 82,738 of 82,738`.

`task.backbone_lr_scale` trains the backbone at `lr` times this value, as pretrained
weights usually need a lower rate than a new decoder. For example, to fine-tune the last 4
blocks of Midnight at a tenth of the decoder's rate:

```yaml
mean: MIDNIGHT_MEAN
std: MIDNIGHT_STD
model:
  name: smp:unet
  num_classes: 6
  encoder_name: midnight-12k
  encoder_kwargs: {adaptation: {type: last_n, n: 4}}
task:
  lr: 1.0e-3                # decoder and resampling layers
  backbone_lr_scale: 0.1    # backbone: 1.0e-4
  warmup_epochs: 1
```

- The backbone is the ViT of a foundation-model encoder, else the whole encoder.
- Both rates follow the same warmup and cosine decay, and are logged as `lr/decoder` and
  `lr/backbone`; `train/lr` is the decoder's. A frozen backbone has no `lr/backbone`.
- The default, 1.0, trains every weight at `lr` and logs only `train/lr`.
- A run cannot be resumed after switching between 1.0 and another value.

### From a config file

The same setup without writing a script: one YAML file per experiment. Copy
[`config.example.yaml`](config.example.yaml), which lists every section with its defaults.

```bash
python -m pathotrain.segmentation.train config.yaml
python -m pathotrain.segmentation.train config.yaml --resume runs/exp01/checkpoints/last.ckpt
```

```yaml
name: exp01                 # MLflow experiment
seed: 0
output_dir: runs/exp01      # config.yaml, checkpoints/, logs/
mean: IMAGENET_MEAN         # or MIDNIGHT_MEAN, or 3 numbers in [0, 1]
std: IMAGENET_STD
model: {name: "smp:unet", num_classes: 6, encoder_name: resnet34, encoder_weights: imagenet}
loss: {name: FocalDiceLoss, gamma: 2.0}        # optional, default CEDiceLoss
task: {lr: 1.0e-3, warmup_epochs: 1}           # SegmentationTask
trainer: {max_epochs: 50, precision: bf16-mixed}
early_stopping: {patience: 10}                 # optional
augmentation: {blur: 0.2, jpeg: 0.2}           # optional, train_transform
loader: {batch_size: 16, num_workers: 8}
data:
  class_map: {tumor: 1, stroma: 2}             # the rest goes to SegmentationTileGenerator
  roi_class: roi
  color: {icc: false, stain_normalization: null}  # optional, see Colour below
  train: {slides: [data/train/slides], annotations: [data/train/geojson], tiling: {tile_size: 512, tile_mpp: 0.5}}
  val: {slides: [data/val/slides], annotations: [data/val/geojson], tiling: {tile_size: 512, tile_mpp: 0.5}}
```

A split can read tiles already on disk instead of slides (`SegmentationTileFolderDataset`):
`{root: tiles/train}` from `export_segmentation_tiles`, or `{images: bcss/images, masks: bcss/masks}`
paired by file stem. Tiles of different sizes need `augmentation.crop`.

- The config is copied to `output_dir/config.yaml`, uploaded to the MLflow run,
  logged as flat params (`loss.gamma`, ...) and stored in both checkpoints. A
  different config for an existing `output_dir` is refused unless `--resume`.
- `init_weights: best.ckpt` starts a new run from a checkpoint's weights (fine-tuning on
  new data); the `model` section must build the same architecture. Unlike `--resume`, the
  optimizer, schedule and epoch count start afresh.
- On resume, `max_epochs` may grow: the learning-rate schedule is rebuilt for
  the new length.
- `load_model("runs/exp01/checkpoints/best.ckpt")` returns the model and its config.
- Loader workers start with `forkserver` (forking the threaded training process can
  deadlock them; FastSlide refuses forked workers). `multiprocessing_context: fork`
  under `loader` starts them faster.
- `val_loader` updates `loader`'s settings for validation and eval, e.g.
  `val_loader: {batch_size: 32}` (no gradients, so a larger batch fits; scores don't
  change) or `{batch_size: 1}` for val/test images of mixed sizes.

#### Colour

`data.color` sets patchology's `ColorConfig` for tiles read from slides. Everything is
off by default.

```yaml
data:
  color:
    icc: true                     # convert tiles to sRGB by the slide's ICC profile
    stain_normalization: macenko  # or null; H&E only
    stain_target: stains.json     # optional; default: the classic reference stains
    stain_sample_tiles: 64        # tiles per slide its own stains are estimated from
```

- ICC conversion runs first, then stain normalisation. Slides without an ICC profile
  are not converted.
- `stain_target` is a reference image, or a `.json` of your cohort's stains from
  `python -m patchology.utilities.estimate_stains stains.json slides/` (add `--icc` when
  training with `icc: true`).
- Use the same settings for training, validation and inference. A `color` in a split
  replaces the whole shared section for that split, e.g. to test robustness.
- Tile folders ignore `color`: their colours are fixed when the tiles are exported (pass
  `color=ColorConfig(...)` to the exporter).
- The exported model card records both, and pathoinfer applies them. Cards with stain
  normalisation need a pathoinfer newer than 0.2.4.

### Evaluation

Score a checkpoint on a held-out split. `best.ckpt` was chosen on `val`, so
report a `test` split: add one under `data` (as `val`) and pass that config.

```bash
python -m pathotrain.segmentation.eval runs/exp01/checkpoints/best.ckpt --config config.yaml
python -m pathotrain.segmentation.eval runs/exp01/checkpoints/best.ckpt --split val
```

- The model, normalisation and task settings come from the checkpoint; `data`,
  `loader`, `val_loader` and `trainer` too, unless `--config` gives them.
- Prints the metrics as JSON keyed by the split (`test/miou`, `test/iou_<class>`,
  `test/loss`). Runs on one device. `evaluate(checkpoint, split, config)` returns them.
- With `mlflow_db` in the config (the checkpoint's or `--config`'s) or
  `--mlflow-db ~/project/mlflow.db`, the metrics are also logged there as a run
  `eval-<split>` of the experiment, next to its training run.
- Scores are per tile: with `tile_overlap`, shared pixels count more than once.

### Inference

`load_model` rebuilds the model from the config stored in the checkpoint and
loads its weights. Prepare tiles as in training: a `(H, W, 3)` uint8 tile, to
`[0, 1]`, normalised with the training mean/std.

```python
import torch
from torchvision.transforms.v2.functional import normalize
from pathotrain.dataloader.base import to_image_tensor
from pathotrain.experiment import normalisation
from pathotrain.segmentation.train import load_model

model, cfg = load_model("runs/exp01/checkpoints/best.ckpt")
model.eval().cuda()
mean, std = normalisation(cfg, "mean"), normalisation(cfg, "std")

x = normalize(to_image_tensor(tile), mean, std)[None].cuda()  # (1, 3, H, W)
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    mask = model(x).argmax(1)[0].cpu().numpy()  # (H, W) class labels
```

Whole slides: tile at the size and µm/px the model trained on, and run the
above on each tile:

```python
from patchology import ColorConfig, TileGenerator, TilingConfig

tiling = TilingConfig(**cfg["data"]["train"]["tiling"])
color = ColorConfig(**cfg["data"].get("color", {}))
for (x0, y0), tile in TileGenerator("slide.tif", tiling=tiling, color=color):
    ...  # (x0, y0): the tile's top-left corner in level-0 slide pixels
```

### ONNX export

```bash
pip install "pathotrain[export]"   # onnx, onnxruntime
python -m pathotrain.segmentation.export runs/exp01/checkpoints/best.ckpt models/seg01/model.onnx \
    --name tumour-seg --version 1 --overlap 0.25
# trained on tile folders: also --mpp 0.5 --icc (or --no-icc)
```

The output folder is a pathoinfer model folder: `model.onnx` plus `model_card.json`
(pathoinfer's ModelCard, also embedded under the `model_card` metadata key):

- `input.mpp` and `input.icc` come from the training config (`tiling.tile_mpp`,
  `data.color.icc`, default off). A model trained on tile folders has neither, so
  `--mpp` and `--icc`/`--no-icc` are required; on slide-trained models they must agree
  with the config or the export refuses.
- `input.stain_normalization` also comes from `data.color`, with the target's stain values,
  so a `stain_target` file must still be there at export. If tile folders were exported
  with stain normalisation, pass `--stain-target` (`reference`, an image or a `.json`);
  nothing else records it, and the export cannot warn you.
- Classes are `{id, name, color}`: names from `task.class_names`, else the class map
  (label 0 is `background`, the card's `background_id`); an unnamed class stops the
  export. Colours are tab20 unless the top-level `class_colors` overrides them
  (`{name: [r, g, b]}`, 0-255; not under `task`, whose keys are task arguments).
- `--name` (default: the config's name), `--version` (default `1`), `--overlap`
  (`recommended_overlap`, default 0.25). `provenance.training_run_id` is the MLflow
  run that wrote the checkpoint.

- Input `image` (batch, 3, size, size) float32, normalised as in training;
  output `logits` (batch, num_classes, size, size). The batch is dynamic; the
  side is the training tile (or crop) unless `--size`.
- The `pathotrain` metadata key (kept as the card's provenance) holds `mean`,
  `std`, `tile_size`, `tile_mpp`, `class_names` and `class_map`.
- Export checks ONNX Runtime against PyTorch on random images. Weights over
  2 GB (e.g. Midnight encoders) go to `model.onnx.data`; keep it beside the graph.
- Weights are fp32. Convert to fp16 or quantise to int8 from this file, then
  check the result with the same tiles.
- `--register NAME` also logs the graph to MLflow (`--mlflow-db`, else the
  config's `mlflow_db`) as a run `export` and registers it as a new version of
  the model `NAME`, with the metadata above. Load a version with
  `mlflow.onnx.load_model("models:/NAME/2")`, or set an alias such as `@champion`
  on it in the MLflow UI and load `models:/NAME@champion`.

### Checkpoints

`ModelCheckpoint(dirpath, monitor="val/miou", mode="max", log_artifact=False, config=None)` writes:

| File | When | Contents |
|---|---|---|
| `best.ckpt` | `monitor` beats the best so far (strictly; NaN never counts) | weights only: `model`, `epoch`, `step`, `monitor`, `value` (+ `config`) |
| `best.json` | with `best.ckpt` | `monitor`, `value`, `epoch`, `step` and all `metrics` of that validation |
| `last.ckpt` | after every epoch | `model`, `optimizer`, `epoch`, `step` and callback state, for resuming (+ `config`) |

- Resume with `trainer.fit(..., ckpt_path="checkpoints/last.ckpt")`. The
  scheduler is rebuilt for this run and replayed to the saved step, so a longer
  `max_epochs` works; schedulers must depend on the step count only. The best
  value and epoch, and `EarlyStopping`'s patience counter, are restored, so the
  first resumed epoch only replaces `best.ckpt` if it really is better.
- At the end of training, `best/<monitor>`, `best/epoch` and the
  `best_checkpoint` path are logged to every logger. With `log_artifact=True`,
  `best.ckpt` is also uploaded to the MLflow run.
- `model` is a plain state dict, so loading needs no Fabric:

  ```python
  ckpt = torch.load("checkpoints/best.ckpt", map_location="cpu", weights_only=False)
  model = build_model("smp:unet", num_classes=6, encoder_name="resnet34", encoder_weights=None)
  model.load_state_dict(ckpt["model"])
  ```

### CSV logs

Add a `CSVLogger` to save metrics, loss and learning rate per epoch or per step
for a run. `TrainerConfig.log_interval` chooses which:

```python
from pathotrain.engine import CSVLogger

trainer = Trainer(
    TrainerConfig(max_epochs=50, log_interval="epoch"),  # or "step", with log_every=50
    callbacks=[ModelCheckpoint("checkpoints")],
    loggers=[CSVLogger("logs"), MLflowLogger()],
)
```

Each run writes to `logs/pathotrain/version_<n>/`:

- `metrics.csv` has one row per log, with columns `step`, `epoch`, `train/loss`,
  `train/lr`, `val/loss`, `val/miou`, `val/iou_<class>` and finally `best/...`; with
  `task.backbone_lr_scale`, also `lr/decoder` and `lr/backbone`.
  - `log_interval="epoch"` (default): one row per epoch. `train/loss` is the mean
    over the epoch's steps (and all GPUs), and `train/lr` is the rate at the end
    of the epoch.
  - `log_interval="step"`: a `train/loss` and `train/lr` row every `log_every`
    optimizer steps, plus one validation row per epoch.
- `hparams.csv` holds the `name,value` pairs of the trainer config, `hparams=`
  and `best_checkpoint`.

### Hyperparameter sweeps

`sweep` runs an Optuna study. The objective receives the per-trial callbacks
and loggers and passes them to its `Trainer`:

- **Pruning:** `OptunaPruning` on `monitor` (`val/miou` by default) lets the
  pruner (median by default) stop trials that fall behind.
- **MLflow:** each trial is a child run `trial-<n>` under one parent run per study.
- **Checkpoints:** by default, **no model weights are saved**. Pass
  `checkpoint_dir="sweep_ckpt"` to keep `best.ckpt` / `last.ckpt` per trial in
  `sweep_ckpt/trial-<n>/`.
- **Trials CSV:** `csv_path="trials.csv"` rewrites a CSV after every trial with
  one row per trial: `number`, `state` (`COMPLETE`, `PRUNED`, `FAIL`),
  `value`, `duration_s` and one column per hyperparameter.

```python
import optuna
from pathotrain.engine import sweep


def objective(trial, callbacks, loggers):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    arch = trial.suggest_categorical("arch", ["smp:unet", "smp:deeplabv3plus"])
    task = SegmentationTask(build_model(arch, 6, encoder_weights="imagenet"), 6, lr=lr)
    trainer = Trainer(TrainerConfig(max_epochs=30, devices=1), callbacks=callbacks, loggers=loggers)
    return trainer.fit(task, train_loader, val_loader, hparams=trial.params)["val/miou"]


study = sweep(
    objective,
    n_trials=50,
    study_name="seg-v1",
    storage="sqlite:///sweep.db",
    sampler=optuna.samplers.GPSampler(),  # Gaussian-process BO; TPE by default
    csv_path="trials.csv",
    mlflow_db="~/project/mlflow.db",  # optional, else MLFLOW_TRACKING_URI
)
```

Each trial runs on a single device. To use several GPUs, start one process per
GPU (`CUDA_VISIBLE_DEVICES=i`) with the same `study_name` and `storage`. They
all keep `trials.csv` up to date for the whole study.

## License

Apache License 2.0, see [LICENSE](LICENSE).
