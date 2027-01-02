# pathotrain - pathosam

> [!WARNING]
> For research use only. Not a medical device.

SAM 3 for prompted and interactive segmentation of pathology images: an annotator clicks
or boxes a cell and gets its mask. The package builds on transformers' SAM 3 models: it
scores them with prompts simulated from the ground truth, zero-shot or fine-tuned, and
fine-tunes the point and box model.

SAM 3 (`facebook/sam3`) is gated on Hugging Face and released under the SAM License (see
the [pathofm README](../pathofm/README.md#sam-3-dense-backbone-gated)).

## Zero-shot baselines

```bash
cp src/pathotrain/pathosam/configs/zeroshot.example.yaml zeroshot.yaml   # set the paths
python -m pathotrain.pathosam.eval zeroshot.yaml --split val --out val.json
python -m pathotrain.pathosam.eval zeroshot.yaml --split test --only tracker
```

The data is an `InstanceTileFolderDataset` (see the dataloader README). Each tile is
encoded once and reused for every prompt.

**`tracker`: SAM 3's point and box model (`Sam3TrackerModel`), one nucleus per prompt.**
Every nucleus of at least `min_size` px is prompted with:

- a box, for each jitter in `tracker.box_jitter` (each side moved by up to that share of
  the box's size);
- a click at its centre (the pixel farthest from its boundary), then corrective clicks up
  to `tracker.max_clicks`. Each round adds one click and feeds the previous mask back in.

A corrective click follows RITM's NoC protocol: it goes to the deepest pixel of either the
missed or the extra region, whichever is deeper. A click in a missed region is positive,
one in an extra region negative. The simulation is in `pathosam.prompts`, so fine-tuning
can reuse it.

| Metric | Meaning |
|---|---|
| `iou_box_<jitter>` | mean IoU from one box |
| `iou_click<k>` | mean IoU after k clicks |
| `noc85`, `noc90` | mean clicks to reach 85% or 90% IoU (`max_clicks` when never) |
| `fail85`, `fail90` | share of nuclei that never reach it |

**`exemplar`: SAM 3's concept model (`Sam3Model`) with one example box per nucleus type.**
For each type present in a tile, the box of one of its nuclei asks for "all nuclei like
this one". Every detection takes that type, and overlaps go to the higher score. The result
is scored like `cellseg.eval` (`bpq`, `mpq`, `pq_<type>`, `dq`, `sq`) at every threshold in
`exemplar.thresholds`, so it compares directly with the trained cellseg models. The example
nucleus itself counts, as an annotator's box would.

**`text`: SAM 3's concept model with text prompts alone** (with a `text` section in the
config). It's scored exactly as `cellseg.prompted` scores text prompts, with the same
`prompts`, `thresholds`, `mask_threshold` and `batch_size`. One phrase per type gives
typed PQ; a single phrase (`prompts: cell`) gives binary PQ only.

**`grounded`: a VLM's boxes, segmented by SAM 3's point and box model** (with a
`grounded` section in the config). Qwen3-VL (`grounded.vlm`, from `pathovlm`'s models) is
asked to box every object of each phrase in `grounded.prompts`; each box goes to the
tracker's model (fine-tuned with `--checkpoint`, exported with `--onnx`) for one mask,
which takes the phrase's type. `grounded.scale` enlarges the tile the VLM sees, since
Qwen3-VL's 32 px per token is coarse for nuclei. It's scored with the same PQ metrics, at one point since
the boxes carry no score, plus `boxes_per_tile`. Compare it with `tracker`'s `iou_box_0.0`
(the same masks from true boxes) to see what the VLM's boxes cost.

Metrics are keyed `<split>/<evaluation>/<metric>`.

## Fine-tuning the point and box model

```bash
cp src/pathotrain/pathosam/configs/interactive.example.yaml interactive.yaml   # set the paths
python -m pathotrain.pathosam.train interactive.yaml
python -m pathotrain.pathosam.eval zeroshot.yaml --split test --only tracker \
    --checkpoint runs/pathosam-interactive/checkpoints/best.ckpt
```

The image encoder stays frozen; the prompt encoder and mask decoder train (4.2M of 458M
parameters), and checkpoints hold only those. Each training step simulates an interactive
session for up to `task.objects` nuclei per tile, as SAM was trained:

- **First prompt:** a jittered box (with probability `task.box_share`), else one click
  sampled inside the nucleus.
- **Then corrective clicks:** `task.rounds - 1` of them, each sampled uniformly from the
  previous prediction's error. A click where the nucleus was missed is positive, one
  where the prediction spilled over is negative. The previous mask is fed back each
  round.
- **Loss, every round:** focal (weight 20) plus Dice on the mask, and the MSE between
  predicted and true IoU. A single first click predicts three masks: the mask loss trains
  only the best one, the IoU loss all three. Inference keeps the mask with the best
  predicted IoU, so an untrained IoU score picks the wrong mask. Training only the best
  mask's score left the other two drifting upward, and by epoch 3 the wrong mask was
  picked for 44% of first clicks.

Validation runs the same click protocol as `pathosam.eval` with `task.val_clicks` clicks.
`best.ckpt` is chosen on `val/noc90`, the fewest clicks to 90% IoU.

Tiles are normalised with mean = std = 0.5, as SAM 3 expects, and resized to 1008 px inside
the model. At 2 tiles x 16 nuclei per step, one RTX 5090 uses about 14 GB; 4 tiles nears
its 32 GB.

Anything distributed that is built on SAM 3, such as a fine-tuned checkpoint, falls under
the SAM License. A model trained on PanNuke is also non-commercial.

## Fine-tuning the concept model (text prompts)

```bash
cp src/pathotrain/pathosam/configs/concept.example.yaml concept.yaml   # set the paths
python -m pathotrain.pathosam.train concept.yaml
python -m pathotrain.pathosam.eval zeroshot.yaml --split test --only text \
    --checkpoint runs/pathosam-concept/checkpoints/best.ckpt
```

`--checkpoint` routes by model type. A concept checkpoint replaces the `Sam3Model` that
`text` and `exemplar` use. A point and box checkpoint replaces the tracker. The other
evaluations stay zero-shot.

`task_type: concept` fine-tunes `Sam3Model`, which text prompts and the sam3 service's
`/detect` use. The ViT stays frozen, so the tracker still reads the features it was trained
on and the two checkpoints merge into one folder. The text encoder is frozen too, because a
few training phrases would wear down its open vocabulary. The rest trains: 41M parameters,
including the vision neck, text projection, DETR encoder and decoder, and the presence and
mask heads.

- **Prompts:** `task.phrases` maps a nucleus type to its phrases. Type 0 means every
  nucleus. Each tile gets one phrase per step. With probability `task.absent_share`, the
  phrase names a type the tile lacks, which gives no targets, and only the presence head
  learns from it. `task.type_weights` draws types in proportion to their weight (default
  1 each). The example config trains all six PanNuke phrases with `{0: 3, 3: 3}` (cell and
  the rare necrosis more often): test typed mPQ 0.506 at threshold 0.5, against 0.398 for
  zero-shot SAM 3. Training only some types lowers the untrained ones.
- **Loss (DETR-style):** queries are Hungarian-matched to the targets on score, box L1
  and GIoU. The loss adds BCE on every query's score (present prompts only), L1 and GIoU
  on the matched boxes, focal and Dice on the matched masks, and BCE on presence. Only the
  last decoder layer is supervised. The weights are DETR defaults, not tuned for SAM 3.
- **Validation:** every tile is prompted with each type's first phrase. Detections scoring
  at least `task.threshold` (score x presence) are matched to that type's nuclei at mask IoU
  0.5. The task logs `val/text_f1`, `val/text_precision` and `val/text_recall`, plus
  `val/text_f1_<type>`. `best.ckpt` is chosen on `val/text_f1`.

At 4 tiles per step, one RTX 5090 uses about 10 GB at 0.34 s per step.

## Export for serving

```bash
python -m pathotrain.pathosam.export model/ --checkpoint runs/pathosam-interactive/checkpoints/best.ckpt \
    --mpp 0.25 --no-icc --register pathosam
```

This writes the model folder that pathoinfer runs (task `promptable_segmentation`, its
`docs/sam3_runtime.md`) and patholamina's sam3 service loads:

- **`model.safetensors`:** all of SAM 3 (detector and tracker) with the fine-tuned tracker
  merged in, plus SAM 3's `config.json`, processor and tokenizer files and `LICENSE`.
  `Sam3TrackerModel.from_pretrained(folder)` serves clicks and boxes, and
  `Sam3Model.from_pretrained(folder)` serves text prompts.
- **`model_card.json`:** pathoinfer's promptable segmentation card (its
  `docs/model_contract.md`): task `promptable_segmentation`, framework `hf`, `input.mpp`
  (the training mpp), `input.icc` (`--icc`/`--no-icc`), `input.tile_size` (`--size`), and
  `prompt_vocabulary`: the text prompts SAM 3 finds nuclei with on H&E, each `{phrase, synonyms, class_id}`. Set them
  with `--prompt "phrase=synonym,...:class_id"`, repeatable (default: `cell` with
  `nucleus`, `nuclei`; `neoplastic cell` with `tumour cell`, `tumor cell`). Ids default
  to the next unused one; phrases and synonyms must be unique.
- **Classes** are ids `0..max class_id`, each named after its first phrase (`class_<i>`
  for an id no phrase names) in tab20 colours. None is background (`background_id:
  null`), since type 0 is "every nucleus". Base model, checkpoints, the fine-tuned
  halves and the licence are under `provenance.source_metadata`. Cards exported before
  2026-12-03 (framework `transformers`, `input.image_size`) do not load in pathoinfer:
  export again.

Tile folders record no resolution or colour handling, so `--mpp` and `--icc`/`--no-icc`
are required: say whether the training tiles were converted to sRGB with the slide's ICC
profile, and pathoinfer reads slides the same way. Add `--stain-target` if they were stain
normalised.
`--register NAME` logs the folder to MLflow (`--mlflow-db`, default the config's) and
registers it as a new version of NAME, with the card at the version's artifact root. Without
`--checkpoint`, the export is zero-shot SAM 3 (`--checkpoint` is the tracker's).
`--concept-checkpoint` merges a fine-tuned concept model as well, and its `phrases` become
the default `prompt_vocabulary`, with each type as its class id. Either checkpoint can be
given alone; the half without one stays base SAM 3. The two must share mpp and SAM 3
revision.

## ONNX export

```bash
python -m pathotrain.pathosam.export out/ --checkpoint runs/pathosam-interactive/checkpoints/best.ckpt --onnx
python -m pathotrain.pathosam.eval zeroshot.yaml --split test --only tracker --onnx out/
```

As with SAM's own ONNX export, the model is split in two:

- **`encoder.onnx` (1.9 GB):** runs once per tile. It takes the normalised tile
  (mean = std = 0.5) at `--size` px and returns three feature maps, `fpn0`, `fpn1` and
  `fpn2`.
- **`decoder.onnx` (17 MB):** runs once per click, for N objects (`objects` and `points`
  are dynamic axes).
  - Inputs: the feature maps, `points` in tile pixels, and `labels` (1 positive, 0
    negative, 2 and 3 a box's corners after the clicks, -10 padding). Also `mask_input`,
    the previous `low_res` logits, with `has_mask`.
  - Outputs: the single mask (`low_res`, `iou`) for every round after the first, and three
    candidates (`multi_low_res`, `multi_iou`) for an ambiguous first click.
  - Mask logits are 288 x 288. Resize them to 1008, then to the tile, and threshold at 0
    (`pathosam.model.to_tile`).

`pathosam.json` beside the graphs (also stored in each) records the tile size,
normalisation, input and output names, label codes and licence. Export checks both graphs
against PyTorch. `pathosam.export.OnnxTracker` runs them behind the same interface as the
PyTorch model, so `pathosam.eval --onnx` scores an export with the same click protocol.

On 756 PanNuke val nuclei, the fine-tuned export matched PyTorch within 0.001 IoU at every
click (ONNX Runtime with CUDA). The encoder's float32 drift is larger on random input than
on real tiles, so its check tolerance is 1e-2. The files are SAM 3's weights, under the
SAM License.

## Notes

- SAM 3's point/box model reads the same image-encoder ViT, with identical weights, as
  `pathofm`'s `sam3` backbone. An encoder fine-tuned in cellseg could therefore be loaded
  into it (not done yet).
- SAM 3 resizes every tile to 1008 px, so a 256 px PanNuke tile is upsampled about 4x.
