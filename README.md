# pathotrain

<p align="center">
  <img src="https://raw.githubusercontent.com/twpkevin06222/pathotrain/main/figures/pathotrain_banner.png" alt="pathotrain: pathology model training on whole-slide tiles" width="100%">
</p>

> [!WARNING]
> For research use only. Not a medical device.

Training on whole slide images (WSI), built on
[patchology](https://github.com/twpkevin06222/patchology) for tiling.

pathotrain turns whole slides and their annotations into tiles and trains
models on them: tissue segmentation, tile classification, cell detection, nucleus
segmentation and typing, interactive and text-prompted segmentation with SAM 3, virtual
staining, self-supervised pretraining of pathology foundation models, image-text models
for zero-shot classification and retrieval, and vision-language models for
pathology VQA. Every task runs from one YAML config on a shared trainer
(Lightning Fabric: one or more GPUs, mixed precision, checkpoints, early
stopping, MLflow and CSV logs, Optuna sweeps), and trained models export to ONNX (or Hugging Face safetensors for
the image-text and vision-language models) for inference.

## Installation

Python 3.12 or newer and an NVIDIA GPU are expected.

```bash
python -m venv .venv && source .venv/bin/activate

# 1. PyTorch built for CUDA 13.0 (the PyPI default build may not match your GPU driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 2. pathotrain; it brings patchology (tiling) and OpenSlide's binaries with it
pip install pathotrain
```

For development, install from a clone in editable mode:

```bash
git clone https://github.com/twpkevin06222/pathotrain.git
cd pathotrain
pip install -e .
pip install pre-commit && pre-commit install  # block commits that contain secrets
```

The core install covers `segmentation`, `cellseg`, `pathosam`, `pathofm`,
`dataloader`, `engine`, `registration` and `experiment`. The other modules need an
extra. The full list of extras:

| Extra | Installs | Needed for |
|---|---|---|
| `detection` | rfdetr 1.14.2 (pinned), pycocotools, torch-hungarian | `pathotrain.detection` |
| `histossl` | peft | LoRA adaptation in `pathotrain.histossl`, `pathotrain.pathoclip`, and the ViT encoders of `segmentation` and `cellseg` |
| `pathogen` | diffusers | `pathotrain.pathogen` |
| `pathovlm` | trl (pinned), peft, num2words | `pathotrain.pathovlm` |
| `export` | onnx, onnxruntime-gpu | ONNX export of any trained model |
| `all` | every extra above | everything |

```bash
pip install "pathotrain[detection]"          # one extra
pip install "pathotrain[detection,export]"   # a combination
pip install "pathotrain[all]"                # everything
```

Foundation-model weights (about 4.5 GB each) download from Hugging Face into
`~/.cache/huggingface` on first use; set `HF_HOME` to put them elsewhere. The
pathology foundation models are not gated. SAM 3 (`facebook/sam3`, 3.4 GB), used by
`pathosam` and as an optional `segmentation` / `cellseg` backbone, is gated: request
access on its Hugging Face page and log in with `hf auth login`.

## Getting started

### Architecture

![pathotrain architecture: slides and annotations are tiled by patchology, loaded and augmented by pathotrain.dataloader, trained by the task modules on the shared engine, and exported as checkpoints, ONNX or safetensors for inference](https://raw.githubusercontent.com/twpkevin06222/pathotrain/main/figures/pathotrain_architecture.png)

Slides and their annotations are tiled by patchology, loaded and augmented by
`pathotrain.dataloader`, and trained by a task module on the shared engine.
Trained models are saved as checkpoints and exported to ONNX (or safetensors
for VLMs) for inference; whole-slide inference is
[pathoinfer](https://github.com/twpkevin06222/pathoinfer)'s job (below).

### Train, evaluate, export

Each trainable module ships an example config. Copy it, set the data paths
and train:

```bash
cp src/pathotrain/segmentation/config.example.yaml my_run.yaml   # edit data paths
python -m pathotrain.segmentation.train my_run.yaml
python -m pathotrain.segmentation.eval runs/<name>/checkpoints/best.ckpt
python -m pathotrain.segmentation.export runs/<name>/checkpoints/best.ckpt models/seg01/model.onnx
```

Every run writes to its `output_dir`:

```
runs/<name>/
  config.yaml          the config as run (a changed config is refused unless resuming)
  train.log            console log
  checkpoints/         best.ckpt (weights + config), last.ckpt (full state, for --resume),
                       best.json (best.ckpt's epoch, step and validation metrics)
  logs/version_0/      metrics.csv, hparams.csv
```

`best.json` is rewritten whenever `best.ckpt` is; a metric that was undefined (NaN) is
`null`. `pathovlm` writes it to `output_dir` itself, for its best `checkpoint-N/`:

```json
{
  "monitor": "val/miou",
  "value": 0.742,
  "epoch": 14,
  "step": 5320,
  "metrics": {"val/loss": 0.31, "val/miou": 0.742, "val/iou_tumor": 0.78}
}
```

Set `mlflow_db: ~/project/mlflow.db` in the config to also log to MLflow
(`mlflow ui --backend-store-uri sqlite:///$HOME/project/mlflow.db`).

Every run also logs its resource use under `system/`:

- **Every 10 s (MLflow):** CPU and GPU utilisation, system and GPU memory, GPU
  power, disk and network. Importing pathotrain sets
  `MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=1` unless you set it yourself, so every
  MLflow run in that process records them, including your own `mlflow.start_run()`.
  Export it as `0` to turn them off; set the interval with
  `MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL`.
- **Per epoch, or per log in pathovlm (MLflow and CSV):**
  - PyTorch's peak GPU memory (`gpu_peak_allocated_gb`, `gpu_peak_reserved_gb`).
  - The FLOPs of one optimizer step, counted on the first micro-batch(es) (`step_tflop`).
  - The achieved TFLOP/s over the training time, data loading included
    (`achieved_tflops`).
  - With `trainer.peak_tflops` (the GPU's dense bf16 peak from its spec sheet),
    the model FLOPs utilisation (`mfu`).

The other modules follow the same pattern (`python -m pathotrain.<module>.train
config.yaml`); see each module's README for its data layout and options.

### Choose the selection metric

`checkpoint.monitor` in the config sets the validation metric that picks `best.ckpt`.
`early_stopping.monitor` sets the one that ends training; it does not follow
`checkpoint.monitor`, so change both. For example, to select a segmentation model on
mean IoU without background:

```yaml
checkpoint:
  monitor: val/miou_fg
early_stopping:             # optional; leave out to train every epoch
  monitor: val/miou_fg
  patience: 10
```

`mode` says whether higher (`max`) or lower (`min`) is better. Set it in both sections when
the new metric's direction differs from the default's, e.g. to select on the loss:

```yaml
checkpoint: {monitor: val/loss, mode: min}
early_stopping: {monitor: val/loss, mode: min, patience: 10}
```

| Module | Default | Also available |
|---|---|---|
| `segmentation`, `cellseg` (semantic) | `val/miou` | `val/miou_fg`, `val/iou_<class>`, `val/loss` (min) |
| `cellseg` (instance) | `val/mpq` | `val/bpq`, `val/dq`, `val/sq`, `val/pq_<type>`, `val/loss` (min) |
| `pathocls`, `cellseg.classify` | `val/balanced_acc` | `val/acc`, `val/macro_f1`, `val/auroc`, `val/recall_<class>`, `val/loss` (min) |
| `detection` | `val/map` | `val/map_50`, `val/map_75`, `val/mar_300`, `val/ap_<class>`, `val/loss` (min) |
| `pathosam` (interactive) | `val/noc90` (min) | `val/noc85`, `val/fail85`, `val/fail90` (min); `val/iou_box_0.0`, `val/iou_click<k>` (max) |
| `pathosam` (concept) | `val/text_f1` | `val/text_precision`, `val/text_recall`, `val/text_f1_<type>` |
| `pathogen` | `val/ssim` | `val/psnr`, `val/loss` (min) |
| `histossl` | `probe/balanced_acc` with `eval`, else `val/loss` (min) | with `eval`: `acc`, `balanced_acc`, `macro_f1`, `auroc` under `probe/` and `knn/`; with a dense probe: `dense/miou`, `dense/acc`, `dense/iou_<class index>` |
| `pathoclip` | `zs/balanced_acc` with `eval`, else `val/recall_mean` | `val/i2t_r<k>`, `val/t2i_r<k>` (k = 1, 5, 10), `val/loss` (min); with `eval`: `zs/acc`, `zs/macro_f1`, and `probe/`, `knn/` as for `histossl` if the probe is on |
| `pathovlm` | `val/closed_acc` | `val/open_em`, `val/open_f1`, `val/loss`; the direction is set for you, and there is no `early_stopping` section |

Higher is better unless marked (min). Check the spelling: except in `pathovlm`, a metric that
is never logged only gives a warning at the end of training, with no `best.ckpt`.

### Run a model on whole slides with pathoinfer

These exports write a **pathoinfer model folder**: the ONNX file plus `model_card.json`,
the ModelCard that tells pathoinfer the tile size, resolution, normalisation, classes and
outputs. Export each into its own empty folder.

| Export | pathoinfer task | Slide-level result |
|---|---|---|
| `segmentation.export` | `segmentation` | one polygon per region |
| `pathocls.export` | `classification` | one object per tile with class probabilities, heatmaps, threshold regions |
| `detection.export` | `detection` | one object per detection |
| `cellseg.export` (instance models) | `instance` | one polygon per nucleus with its type |

```bash
python -m pathotrain.pathocls.export runs/cls01/checkpoints/best.ckpt models/cls01/model.onnx \
    --mpp 0.5 --icc
pathoinfer card validate models/cls01     # the card is valid and matches the graph
pathoinfer run my_run.yaml                # task: classification, model: models/cls01
```

pathotrain and pathoinfer never import each other; the model folder is the only link,
and pathoinfer owns the card's schema. Models trained on tile folders need `--mpp` and
`--icc`/`--no-icc` at export, as nothing else records them, and `--stain-target` if the
tiles were stain normalised. `pathocls` exports
`recommended_overlap: 0`: set `tiling.overlap` in the pathoinfer run config (e.g. 0.25)
so neighbouring tiles are averaged into a smoother heatmap. `pathosam` and `pathovlm`
exports write folders for promptable segmentation and VQA, which pathoinfer does not run
on whole slides yet.

## Trainable modules

| Module | Task | Framework | Example config |
|---|---|---|---|
| [`segmentation`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/segmentation/README.md) | Tissue / region segmentation from GeoJSON annotations | [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (U-Net, U-Net++, DeepLabV3+, UPerNet, SegFormer, ...), [nnU-Net](https://github.com/MIC-DKFZ/dynamic-network-architectures) networks, and `pathofm` backbones as encoders | `segmentation/config.example.yaml` |
| [`cellseg`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/cellseg/README.md) | Nucleus segmentation and typing: semantic, instance (HoVer-Net style, PQ metrics, ONNX export), a CellViT++ cell classifier, and zero-shot SAM 3 from text prompts | HoVer-Net, HoVer-NeXt and CellViT written from the papers, on timm ImageNet or `pathofm` encoders | `cellseg/configs/*.example.yaml` |
| [`pathosam`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/pathosam/README.md) | Interactive (click / box), example-box and text-prompt segmentation with SAM 3: zero-shot baselines with simulated prompts (IoU, clicks to 85 / 90% IoU, PQ), fine-tuning of the click / box model on simulated sessions and of the text model on typed nuclei, and export of one serving folder with a prompt vocabulary | [transformers](https://github.com/huggingface/transformers) SAM 3 (`Sam3TrackerModel`, `Sam3Model`; gated, SAM License) | `pathosam/configs/*.example.yaml` |
| [`pathocls`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/pathocls/README.md) | Tile classification: a linear probe on a frozen foundation model (cached embeddings, or online with augmentation) or a fine-tuned one, exported to ONNX for pathoinfer | `pathofm` backbones (or histossl checkpoints) or timm models, with a linear or MLP head | `pathocls/config.example.yaml` |
| [`detection`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/detection/README.md) | Cell / object detection | [RF-DETR](https://github.com/roboflow/rf-detr) nano to large (DINOv2 backbone, DETR decoder), COCO-pretrained | `detection/config.example.yaml` |
| [`pathogen`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/pathogen/README.md) | Virtual staining (e.g. H&E to IHC) from registered tile pairs | [diffusers](https://github.com/huggingface/diffusers): latent diffusion with a frozen SD VAE and a UNet (DDPM / DDIM), or SiT with rectified flow and REPA | `pathogen/config.example.yaml` |
| [`histossl`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/histossl/README.md) | Self-supervised (continued) pretraining of pathology foundation models | DINOv2 (DINO + iBOT + KoLeo / KDE, incl. the OpenMidnight recipe), teacher-JEPA, LeJEPA; full, last-N or LoRA ([peft](https://github.com/huggingface/peft)) adaptation; linear, kNN and dense probes | `histossl/configs/*.example.yaml` |
| [`pathoclip`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/pathoclip/README.md) | Image-text contrastive fine-tuning on pathology captions, for zero-shot tile classification and image-text retrieval | [transformers](https://github.com/huggingface/transformers) SigLIP 2 (base, so400m) with its sigmoid loss, LoRA ([peft](https://github.com/huggingface/peft)) or full, on one or both towers; or a frozen `pathofm` image tower (LiT) with cached embeddings; ARCH data | `pathoclip/configs/*.example.yaml` |
| [`pathovlm`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/pathovlm/README.md) | VLM fine-tuning and post-training for pathology VQA | [transformers](https://github.com/huggingface/transformers) Qwen3-VL and SmolVLM2 with LoRA ([peft](https://github.com/huggingface/peft)); [TRL](https://github.com/huggingface/trl) stages: SFT, DPO / MPO, KTO, GRPO / GSPO, RLOO, on-policy distillation, online DPO; logged like the other modules; PathVQA data | `pathovlm/configs/*.example.yaml` |

## Helper modules

These support the trainable modules and have no training of their own.

| Module | What it provides |
|---|---|
| [`dataloader`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/dataloader/README.md) | PyTorch datasets for slides and tiles: segmentation (GeoJSON masks), detection, classification (class folders or CSV), unlabelled tiles with multi-crop views, paired tiles, VQA image-question-answer rows (with a PathVQA converter); tile export to disk; augmentation (HED / HSV stain jitter, flips, rotations, blur, JPEG, RandAugment) |
| `engine` | The trainer all tasks share: `Task` contract, `Trainer` on Lightning Fabric (devices, DDP, mixed precision, gradient accumulation and clipping), `ModelCheckpoint` / `EarlyStopping` callbacks, MLflow and CSV loggers, warmup-cosine schedule, Optuna `sweep`, YAML config loading |
| [`pathofm`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/pathofm/README.md) | Pathology foundation models, and SAM 3's image encoder, as frozen or trainable backbones, with their model-card preprocessing and tile / dense embeddings (see below) |
| [`registration`](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/registration/README.md) | Rigid alignment of a non-H&E slide (IHC, special stain) to its H&E slide, with an overlay check; feeds paired tiles to `pathogen` |
| `experiment.py` | The plumbing behind every config-driven `train` / `eval` / `export` command: `start` (copy the config, start `train.log`, seed), `fit` (wire trainer, callbacks, loggers and data loaders from the config), `evaluate` / `log_eval`, `export_onnx` (ONNX graph with its preprocessing metadata), `register_onnx` and `register_folder` (MLflow model registry), and config `normalisation` presets |

### Foundation models in `pathofm`

The pathology foundation models are open: MIT or Apache-2.0, not gated. SAM 3 is the
exception: gated, under the SAM License (commercial use allowed, but anything you
distribute that is built on it stays under that licence). Revisions are pinned, so the
weights never change under a run.

| Name | Weights | Architecture | Normalisation |
|---|---|---|---|
| `midnight-12k` | [kaiko-ai/midnight](https://huggingface.co/kaiko-ai/midnight) | DINOv2 ViT-g/14, 1.1B parameters | mean = std = 0.5 |
| `spectra-midnight-12k` | [medarc/Midnight-12k-SPECTRA](https://huggingface.co/medarc/Midnight-12k-SPECTRA) | as midnight-12k, tuned for scanner, stain and centre robustness | mean = std = 0.5 |
| `openmidnight-1.1` | [medarc/OpenMidnight-1.1](https://huggingface.co/medarc/OpenMidnight-1.1) | DINOv2 ViT-g/14 with 4 registers, converted from timm on load | ImageNet |
| `sam3` | [facebook/sam3](https://huggingface.co/facebook/sam3) (gated) | SAM 3's image encoder, ViT-L/14, 446M parameters; any tile size (RoPE recomputed per grid) | mean = std = 0.5 |

`sam3` has no CLS token, so it serves dense tasks only: a `segmentation` encoder
(`encoder_name: sam3`) or a `cellseg:cellvit` backbone (`backbone: sam3`), frozen or
fine-tuned with LoRA (`adaptation: {type: lora, rank: 8}`). `build_encoder` and the tile
(classification) embedding take the three pathology models.

```python
from pathotrain.pathofm import build_encoder

backbone, transform = build_encoder("openmidnight-1.1")  # model + its model-card preprocessing
```

## Logging

Logs (via loguru) show `INFO` and above by default. Each library has its own
level, so you can turn one up without the other:

```bash
export PATHOTRAIN_LOG_LEVEL=DEBUG    # pathotrain: DEBUG, ALL for everything, WARNING for less
export PATCHOLOGY_LOG_LEVEL=WARNING  # patchology (tiling) messages
```

If your application configures loguru itself (removes the default handler
before importing pathotrain), that setup is left untouched.

## License

Apache License 2.0, see [LICENSE](https://github.com/twpkevin06222/pathotrain/blob/main/LICENSE).
