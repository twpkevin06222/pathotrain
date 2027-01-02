# Changelog

All notable changes to pathotrain are listed here. Versions follow
[Semantic Versioning](https://semver.org/): before 1.0.0, a minor release
(0.2.0) may contain breaking changes and a patch release (0.1.1) contains
fixes only.

## Unreleased

- Fixed: exports left stain normalisation out of the model card without a word, so
  pathoinfer ran Macenko-trained models on tiles that were not normalised. Cards now record
  it (`input.stain_normalization`) from `data.color`; for models trained on normalised tile
  folders, pass the new `--stain-target`. Export such models again. Their cards need a
  pathoinfer newer than 0.2.4; other cards are unchanged.

## 0.1.5

- Added: `best.json` beside `best.ckpt` (in `output_dir` for `pathovlm`), with the
  monitored metric, its value, the epoch, the step and all metrics of that validation.
- Added: `task.backbone_lr_scale` in `segmentation` trains the encoder at `lr` times this,
  logged as `lr/backbone` and `lr/decoder`. The default, 1.0, changes nothing.
- Added: `segmentation` training logs how many backbone and decoder parameters train.
- Fixed: `encoder_kwargs: {freeze: true}` was ignored for CNN encoders (e.g. `resnet34`),
  which trained anyway; it now freezes them. Other `encoder_kwargs` keys, also ignored
  before, are an error for them: remove them from the config.
- Fixed: `adaptation: {type: last_n}` crashed on the `sam3` encoder.
- Changed: the `detection` extra now installs rfdetr 1.14.2 (was 1.11.2) and
  torch-hungarian 0.4.0 (was 0.1.0rc0). Existing checkpoints still load.
- Fixed: a run resumed with `--resume` continued at too low a learning rate when
  `warmup_epochs` was 0 (the cosine decay was applied twice), e.g. at half the right
  rate from the middle of a run.

## 0.1.4

- Added: a log line when early stopping ends training, with the epoch, the metric
  and its best value.

## 0.1.3

- Fixed: `pathosam.export` left `input.icc` out of the model card, so pathoinfer
  assumed `true`. The model folder now needs `--icc` or `--no-icc`, as the
  `cellseg` and `pathocls` exports do. Export again any model whose training
  tiles were not ICC-converted, or set `"icc": false` under `input` in its
  `model_card.json`.

## 0.1.2

- Fixed: `color` in a slide-tiling config (e.g. `data.color: {icc: true}`)
  crashed `segmentation`, `detection` and `histossl`; it now sets patchology's
  `ColorConfig`. The example configs list its ICC and stain normalisation
  settings.
- Fixed: model cards of slide-trained `segmentation` and `detection` models said
  `icc: true` when the config set no `color`, though training ran without ICC.
  Re-export such models, unless they trained with a development version of
  patchology from before 2026-11-09 (before 0.1.0), which converted by default:
  their `icc: true` is correct, and a 0.1.2 export would say `false`.
- Fixed: the `detection` extra now requires torch < 2.16, which removed an API
  that the pinned rfdetr calls on import.

## 0.1.1

- `adaptation.dora: true` trains DoRA adapters instead of plain LoRA in
  `histossl`, `segmentation`, `cellseg`, `pathoclip` and `pathovlm`; exports
  merge them like LoRA.

## 0.1.0

First public release. Requires Python 3.12+ and patchology 0.1.1+; tested on
Python 3.12 and 3.13 on Linux. An NVIDIA GPU is expected for training.

### Training

- One YAML config per run on a shared Lightning Fabric trainer (`engine`): one
  or more GPUs, mixed precision, checkpoints, early stopping, MLflow and CSV
  logs, and Optuna sweeps (`experiment`).
- `segmentation`: tissue / region segmentation from GeoJSON annotations with
  segmentation_models_pytorch, nnU-Net networks, or `pathofm` encoders.
- `cellseg`: nucleus segmentation and typing (semantic, HoVer-Net style
  instance, CellViT++ classifier, zero-shot SAM 3 from text prompts).
- `pathosam`: SAM 3 interactive (click / box), example-box and text-prompt
  segmentation: zero-shot baselines, fine-tuning, and export of one serving
  folder with a model card pathoinfer accepts.
- `pathocls`: tile classification with a linear probe or fine-tuned
  foundation model.
- `detection` (extra): cell / object detection with RF-DETR.
- `pathogen` (extra): virtual staining from registered tile pairs (latent
  diffusion, or SiT with rectified flow and REPA).
- `histossl` (extra): self-supervised continued pretraining of pathology
  foundation models (DINOv2, teacher-JEPA, LeJEPA), with linear, kNN and
  dense probes.
- `pathoclip`: image-text contrastive fine-tuning (SigLIP 2, or LiT on a
  frozen `pathofm` tower).
- `pathovlm` (extra): VLM fine-tuning and post-training for pathology VQA
  (Qwen3-VL, SmolVLM2; SFT, DPO / MPO, KTO, GRPO / GSPO, RLOO, distillation,
  online DPO).

### Building blocks

- `dataloader`: PyTorch datasets for slides and tiles, tile export, and stain
  and geometric augmentation.
- `pathofm`: pathology foundation models (Midnight, OpenMidnight) and SAM 3's
  image encoder as frozen or trainable backbones, with their preprocessing.
- `registration`: rigid alignment of a non-H&E slide to its H&E slide.

### Export

- Trained models export to ONNX (`export` extra), or to Hugging Face
  safetensors for the image-text and vision-language models, for inference
  with pathoinfer.
