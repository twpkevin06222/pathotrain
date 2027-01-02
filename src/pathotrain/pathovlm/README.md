# pathotrain - pathovlm

> [!WARNING]
> For research use only. Not a medical device.

Fine-tuning vision-language models (VLMs) for pathology visual question
answering (VQA): an image, a question about it, a short answer. Training will
use [TRL](https://github.com/huggingface/trl)'s `SFTTrainer` with LoRA adapters
through peft, configured from one YAML file and logged to MLflow and CSV like
the other modules.

> [!NOTE]
> In development. Done: the VQA dataset and PathVQA converter, the model
> registry, the training / generation collator, zero-shot and adapter
> evaluation, LoRA fine-tuning with TRL, and full runs of Qwen3-VL 2B and 4B on
> PathVQA ([results](#lora-fine-tuning-on-pathvqa)), and export of the merged
> model. Next: quantized exports.

```bash
pip install "pathotrain[pathovlm]"   # trl (pinned), peft, num2words (SmolVLM's processor needs it)
```

## Models

| Name | Weights | Size (bf16) | Image input |
|---|---|---|---|
| `qwen3-vl-2b` | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | ~4.5 GB | native resolution, at most 1024 visual tokens (one per 32 x 32 px) |
| `qwen3-vl-4b` | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | ~9 GB | as above |
| `smolvlm2-2.2b` | [HuggingFaceTB/SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) | ~4.5 GB | one 384 px image (~100 tokens) |
| `smolvlm2-500m` | [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | ~1 GB | one 512 px image (~80 tokens); for smoke tests |

All are Apache-2.0 and not gated. Revisions are pinned in `VLMS`, so weights
and chat templates never change under a run.

- **Qwen3-VL** keeps an image at its own resolution up to the token cap: a
  792 x 528 PathVQA figure is ~410 tokens.
- **SmolVLM** would otherwise split an image into 12 sub-images plus the whole
  (~880-1100 tokens); splitting is off by default. Turn it on with
  `load_processor(name, do_image_splitting=True)` when fine detail matters more
  than speed.

```python
from pathotrain.pathovlm import load_processor, load_vlm

model, processor = load_vlm("qwen3-vl-2b")  # bf16, eval mode
processor = load_processor("smolvlm2-500m")  # tokenizer, chat template, image settings only
```

## Data

One JSONL file per split, rows relative to the file's folder (or `root`):

```json
{"image": "images/3f2a....jpg", "question": "is this a carcinoma?", "answer": "yes", "type": "closed"}
```

`type` is `closed` (yes / no) or `open`; when absent it is `closed` for a yes
/ no answer. `VQADataset` returns each row as a dict with the image as an RGB
PIL image.

[PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa) (MIT)
converts to this layout (pinned revision, ~785 MB download, 752 MB written):

```bash
python -m pathotrain.dataloader.vqa ~/data/pathvqa
```

Each image is stored once, named by the hash of its bytes, and images shared
between splits are reported.

| Split | Questions | Images | Closed |
|---|---|---|---|
| train | 19,654 | 2,599 | 50% |
| validation | 6,259 | 832 | 50% |
| test | 6,719 | 858 | 50% |

- One image is in both train and validation; none is shared with test
  (identical files only; a re-encoded copy of a figure would not be caught).
- 55% of train's and 54% of test's closed answers are "yes": always answering
  "yes" scores 0.540 closed accuracy on test, the floor any model must beat.
- 3,223 distinct open answers in train; the most common are organ systems
  ("oral", "cardiovascular", ...).

## Batches

`VQACollator` renders each sample with the model's own chat template: an
optional system message, the user turn (image + question) and, for training,
the assistant's answer.

```python
from torch.utils.data import DataLoader

from pathotrain.dataloader.vqa import VQADataset
from pathotrain.pathovlm import VQACollator, load_processor

processor = load_processor("qwen3-vl-2b")
train = DataLoader(
    VQADataset("pathvqa/train.jsonl"),
    batch_size=8,
    collate_fn=VQACollator(processor, system="You are a pathologist."),
)
batch = next(iter(train))  # input_ids, attention_mask, pixel_values, ..., labels
loss = model(**batch).loss  # on the answer tokens only

generate = VQACollator(processor, generation=True)  # prompts only, left-padded
```

- **Training:** only the answer and the end-of-turn tokens after it carry
  labels; the system message, question, image tokens and padding are -100.
  Each batch checks that the prompt is a prefix of the full chat and that the
  answer tokenises the same inside the chat as on its own, so a template or
  tokenizer change raises instead of training on the wrong tokens.
- **Generation:** left-padded prompts, plus the gold `answers` and `types` to
  score against.
- The collator pickles, so it works in `DataLoader` workers.
- The same collator is TRL's `data_collator` (with `remove_unused_columns=False`
  and dataset preparation skipped), so TRL does not re-tokenise the chats.

## Evaluation

```bash
python -m pathotrain.pathovlm.eval qwen3-vl-2b pathvqa/test.jsonl --out zero_shot/qwen3-vl-2b
python -m pathotrain.pathovlm.eval qwen3-vl-2b pathvqa/test.jsonl --out lora/qwen3-vl-2b \
    --adapter runs/<name>/checkpoint-7371
```

Greedy answers of the pinned base model, zero-shot or with a LoRA adapter from
[training](#training) (merged into the base; the image settings and prompt
come from the checkpoint's `provenance.json`, and an adapter trained on another
model is refused), written to `predictions.csv` (question, answer, type,
prediction) and `metrics.json`. `--max-samples N` scores N evenly spaced
questions for a quick check.

Every question is followed by one answer-format instruction, the same for all
questions and models, LLaVA's: *"Answer the question using a single word or
phrase."* Without one, instruction-tuned models answer in sentences and exact
match scores nearly zero. It is one instruction for every question because the
question type comes from the gold answer: a per-type instruction would give it
away. An instruction that also asked for yes / no on yes/no questions raised
closed accuracy by ~5 points on validation but made Qwen3-VL answer yes / no
to 98% of open questions; this one keeps both types sane (1% of open answers
are yes / no, >= 99% of closed answers contain one).

| Metric | Questions | Meaning |
|---|---|---|
| `closed_acc` | closed | the prediction's first "yes" / "no" equals the gold answer (none: wrong) |
| `closed_parsed` | closed | share of predictions with a "yes" or "no" at all |
| `open_em` | open | prediction equals gold after lowercasing and removing punctuation and articles |
| `open_f1` | open | token F1 between prediction and gold (SQuAD style) |
| `open_recall` | open | share of gold tokens in the prediction (LLaVA-Med style); rewards long answers, read it with EM and F1 |

BLEU is not reported: PathVQA answers are one to three words, too short for
its n-gram statistics.

### Zero-shot baseline on PathVQA test

6,719 questions (3,362 closed, 3,357 open), greedy, the instruction above.

| Model | closed_acc | closed_parsed | open_em | open_f1 | open_recall |
|---|---|---|---|---|---|
| always "yes" | 0.540 | 1.000 | - | - | - |
| `smolvlm2-500m` | 0.516 | 0.981 | 0.010 | 0.028 | 0.033 |
| `qwen3-vl-2b` | 0.632 | 0.998 | 0.039 | 0.062 | 0.062 |
| `smolvlm2-2.2b` | 0.584 | 0.983 | 0.018 | 0.034 | 0.035 |
| `qwen3-vl-4b` | 0.684 | 0.998 | 0.030 | 0.058 | 0.059 |

- Zero-shot, closed accuracy is near chance: SmolVLM2-500M is below the
  always-"yes" floor (0.540 on test), SmolVLM2-2.2B 4 points above it, Qwen3-VL
  9 (2B) and 14 (4B) points above it.
- Open answers are almost never right word for word: PathVQA's open answers
  are textbook phrases ("cortical bone forming the outer shell") a model cannot
  guess without training on the dataset's style. Fine-tuning is expected to
  move these most; the zero-shot open numbers mainly show the floor.

## Training

```bash
cp src/pathotrain/pathovlm/configs/qwen3-vl-2b.example.yaml my_run.yaml   # set data paths
python -m pathotrain.pathovlm.train my_run.yaml
python -m pathotrain.pathovlm.train my_run.yaml --resume runs/<name>/checkpoint-1000
```

LoRA fine-tuning with TRL's `SFTTrainer` (`trl==1.17.1`, pinned): the
answer-only loss of the collator above, adapters on the language model's linear
layers (`q/k/v/o_proj`, `gate/up/down_proj`, chosen by full module name, so the
vision tower stays frozen even where it has layers of the same names), bf16 on
GPU with gradient checkpointing. `adaptation.dora: true` trains DoRA adapters
instead, at about twice the step time and with more memory (see the
[histossl notes](https://github.com/twpkevin06222/pathotrain/blob/main/src/pathotrain/histossl/README.md)).
Example configs: `configs/qwen3-vl-2b.example.yaml`,
`configs/qwen3-vl-4b.example.yaml`.

- **Like every pathotrain run:** the YAML is checked first (unknown keys and
  missing files are errors, all listed at once) and translated to the stage's
  TRL config; the config is copied to `<output_dir>/config.yaml` with a
  `train.log` beside it, and a changed config for an existing run is refused
  unless resuming.
- **Stages:** `stage.name` picks the TRL trainer from
  `pathovlm/stages.py` (`STAGES`: `sft`, `dpo` with preset `mpo`, `kto`, `grpo`
  with preset `gspo`, `rloo`, `distill`, `online_dpo`; see
  [Preference stages](#preference-stages-dpo-kto),
  [RL stages](#rl-stages-grpo-gspo-rloo), [Distillation](#distillation) and
  [Online DPO](#online-dpo)).
  `stage.args` passes any other value of that trainer's
  config class (`SFTConfig` for `sft`), e.g. `{max_grad_norm: 0.5}`. Keys the
  config class does not take, keys pathotrain's sections already set
  (`learning_rate` comes from `trainer.lr`), and values the stage needs as they
  are (`remove_unused_columns` for `sft`) are errors before anything loads. The
  stage is recorded in every checkpoint's `provenance.json`.
- **Logging:** a callback forwards TRL's logs to pathotrain's MLflow and CSV
  loggers under the usual names: `train/loss`, `train/lr`, `val/loss`,
  `val/closed_acc`, ..., end-of-run summary under `run/`, and the best
  checkpoint as `best/<monitor>` plus the `best_checkpoint` parameter. TRL's own
  `report_to` is off.
- **Evaluation** every `trainer.eval_steps` optimizer steps: `val/loss` on
  `data.val_max_samples` evenly spaced validation rows, and answers generated
  for `eval.max_samples` rows with the same instruction as training, scored as
  in [Evaluation](#evaluation). `checkpoint.monitor` (default `val/closed_acc`)
  picks the best checkpoint, which is loaded at the end.
- **Checkpoints:** `<output_dir>/checkpoint-N/` every `eval_steps`, the
  `save_total_limit` latest plus the best: the LoRA adapter
  (`adapter_model.safetensors`, 67 MB for Qwen3-VL-2B at rank 16), optimizer and
  scheduler state for `--resume`, and `provenance.json` (base model and
  revision, image settings, LoRA settings, prompt, git commit, pathotrain and
  TRL versions). `<output_dir>/best.json` holds the best checkpoint's step, epoch
  (fractional) and validation metrics.

```
runs/<name>/
  config.yaml  train.log  best.json
  checkpoint-500/  adapter_model.safetensors  adapter_config.json  provenance.json  optimizer.pt ...
  logs/version_0/metrics.csv
```

Measured on one RTX 5090:

| Run | Steps | Time | Peak GPU | Result |
|---|---|---|---|---|
| smolvlm2-500m, 8 PathVQA rows, train = val (smoke) | 80 | 1 min | - | memorises all 8: closed acc, open EM and F1 = 1.0 by step 20 |
| qwen3-vl-2b, batch 8, 2% of an epoch, 2 evaluations | 50 | 72 s | 8.9 GB | runs end to end; open EM 0.08-0.09 on 128 val rows after 400 examples (zero-shot: 0.04 on test) |
| qwen3-vl-2b example config, 3 epochs, 15 evaluations | 7,371 | 1 h 18 min | ~11 GB (one reading, not tracked) | below; adapter 67 MB |
| qwen3-vl-4b, batch 4 x 2, 3 epochs, 15 evaluations on 512 rows (seed 0) | 7,371 | 2 h 11 min | 17.3 GB | below; adapter 127 MB |
| qwen3-vl-4b example config (batch 4 x 2), 15 evaluations on 2,048 rows (seed 1) | 7,371 | 2 h 35 min | 21.8 GB | below |
| qwen3-vl-4b, batch 8 x 1, eval batch 32 (smoke, 2,048-row evaluations) | 51 | same as 4 x 2 | 27.9 GB | no faster: ~1.0 vs ~1.1 steps/s, evaluation equally long |
| qwen3-vl-4b, batch 4 x 2 without gradient checkpointing (smoke) | - | - | > 32 GB | out of memory at step 12 |

The 4B example already keeps the GPU busy at batch 4 x 2, so the free memory
buys no speed: a larger micro-batch or generation batch is not faster, and
dropping gradient checkpointing does not fit. The time to cut is evaluation: each one (val/loss on
1,024 rows, answers to 2,048) takes ~3 min, ~45 min of a 2 h 35 min run; raise
`trainer.eval_steps` to evaluate less often.

### LoRA fine-tuning on PathVQA

The example configs (rank 16 on all language-model linear layers, lr 2e-4
cosine, 3 epochs, effective batch 8), scored on PathVQA test (6,719 questions)
with `eval --adapter`. "best" is the checkpoint chosen by `val/closed_acc` on
512 validation rows (seed 0) or 2,048 (seed 1, today's default), "final" the
last one.

| Model | Checkpoint | closed_acc | open_em | open_f1 | open_recall |
|---|---|---|---|---|---|
| always "yes" | | 0.540 | - | - | - |
| `qwen3-vl-2b` | zero-shot | 0.632 | 0.039 | 0.062 | 0.062 |
| `qwen3-vl-2b` | seed 0, best (step 4500) | 0.914 | 0.310 | 0.353 | 0.352 |
| `qwen3-vl-2b` | seed 0, final (step 7371) | 0.918 | 0.326 | 0.369 | 0.371 |
| `qwen3-vl-4b` | zero-shot | 0.684 | 0.030 | 0.058 | 0.059 |
| `qwen3-vl-4b` | seed 0, best (step 5000) | 0.932 | 0.331 | 0.378 | 0.379 |
| `qwen3-vl-4b` | seed 0, final (step 7371) | 0.933 | **0.353** | **0.402** | **0.404** |
| `qwen3-vl-4b` | seed 1, best (step 6500) | **0.940** | 0.338 | 0.384 | 0.386 |
| `qwen3-vl-4b` | seed 1, final (step 7371) | 0.936 | 0.343 | 0.391 | 0.394 |

- Fine-tuning is what matters: +28 / +25 points closed accuracy and ~8x open
  EM over zero-shot. 4B over 2B adds ~1.5-2 points closed and ~2-3 points open
  EM and F1, for 1.7x the training time and twice the adapter size.
- Seed to seed (4B, final checkpoints): 0.3 points closed accuracy, 1 point
  open EM and F1. The 2B-to-4B gap is larger than that; differences under ~1
  point between single runs are not.
- `val/loss` is lowest around 1.8 epochs and rises in epoch 3 (2B: 0.937 to
  1.067, 4B: 0.817 to 0.946), but the generated answers keep improving: the
  final checkpoint beats the "best" one on test for both models. Answer-only
  cross-entropy rises as the model grows more confident on the answers it gets
  wrong; it is not the metric to stop on here.
- 512 validation rows (~270 closed) were too few to choose between late
  checkpoints: "best" lost to "final" on test in both seed-0 runs. With 2,048
  (now the default) the choice held up on closed accuracy (best 0.940 vs final
  0.936) but not on open answers (0.338 vs 0.343 EM): `val/closed_acc` picks
  for closed questions. Within seed noise either way.
- Two seeds for 4B, one for 2B, no hyperparameter search.

### Preference stages (DPO, KTO)

PathVQA has no preference data, so it is made from the SFT model's own answers:

```bash
python -m pathotrain.pathovlm.sample runs/<sft>/checkpoint-7371 pathvqa/train.jsonl samples/train.jsonl --n 4
python -m pathotrain.pathovlm.sample runs/<sft>/checkpoint-7371 pathvqa/validation.jsonl samples/val.jsonl --n 4 --max-samples 1024
```

Each row is written again with `samples`: 4 answers sampled at temperature 1
with the checkpoint's prompt and image settings (`<out>.provenance.json` records
the checkpoint and settings). Then a config with `data` pointing at these files
and `stage: {name: dpo, parent: runs/<sft>/checkpoint-7371}` (or `kto`; DPO's
`preset: mpo`). A sample is right by the metrics' rule (`metrics.correct`:
closed `closed_acc`'s yes/no, open exact match after normalisation):

- `dpo`: one pair per question and distinct wrong sample, the gold answer
  chosen. Questions the model always gets right give none.
- `kto`: every distinct sample, desirable when right, shuffled once (KTO reads in
  order).

The parent's adapter is merged into the base and a new LoRA adapter trained on
top, so the reference model is the SFT model. The checkpoint's
`provenance.json` names its `parent`; `eval --adapter` and `export` merge the
chain. The parent's image settings and prompt are required (config errors
otherwise). `val/loss` is the stage's own loss on the val file;
`val/closed_acc` etc. are generated as for SFT.

Smoke run (`qwen3-vl-2b` from its SFT final checkpoint, 1,024 train and 256 val
questions sampled, 40 steps of batch 8, 2026-11-03): sampling ~100 s per 1,024
questions, DPO 1.3 s/step and 10.0 GB peak, KTO 1.0 s/step and 9.4 GB. **The
SFT model has learned PathVQA train:** only 12 of 504 closed train questions got
a wrong sample (13 of 127 on val), against 280 of 520 open ones, so pairs from
train are almost all open questions. Full runs: [Post-training results](#post-training-results-on-pathvqa).

### RL stages (GRPO, GSPO, RLOO)

`stage: {name: grpo, parent: runs/<sft>/checkpoint-7371}` (`preset: gspo` for
sequence-level importance ratios with the GSPO paper's clipping, or `name:
rloo`) on the plain VQA files. For each question the trainer samples
`num_generations` answers (`stage.args`, TRL's default 8; the batch must be a
multiple of it), at most `eval.max_new_tokens` long, and rewards each with
`stages.answer_reward`: 1 or 0 for a closed answer by `closed_acc`'s rule,
token F1 against the gold for an open one. GRPO has no reference model by
default (`beta: 0`); RLOO's (`beta: 0.05`) is the merged parent. There is no
`val/loss` (the trainers' own evaluation would generate a second time), so the
monitor must be a generated score.

Smoke run (`qwen3-vl-2b` from its SFT final checkpoint, batch 8 = one question x
8 answers per step, 30 steps, Hugging Face generation, 2026-11-03):

| Stage | s / step | Peak GPU memory | Groups with no reward spread |
|---|---|---|---|
| grpo | ~1.9 | 8.4 GB | 40-80% |
| grpo, gspo | ~1.9 | 8.4 GB | 80% |
| rloo | ~2.0-2.3 | 8.4 GB | 0-40% |

- With more than one question per batch, TRL 1.17.1 left-pads the prompts but
  keeps the processor's `mm_token_type_ids`, so Qwen3-VL's image positions
  misalign and the forward fails; `QwenGRPOTrainer` / `QwenRLOOTrainer`
  rebuild them from the image tokens (as `QwenDistillationTrainer` does).
- One question per step makes an epoch of PathVQA train ~19,700 steps (~10 h
  at this speed); set `stage.args.max_steps` or `trainer.epochs` below 1.
- Most groups give no gradient: the SFT model already answers most training
  questions the same way 8 times out of 8, and a group whose answers all score
  the same has zero advantage. Expect gains, if any, on open answers.
- Answers are ~3 tokens, so generation is short; vLLM is not used.
- Full runs: [Post-training results](#post-training-results-on-pathvqa).

### Distillation

`stage: {name: distill, teacher: runs/<4b>/checkpoint-7371, parent:
runs/<2b>/checkpoint-7371}` on the plain VQA files: on-policy distillation
(TRL's `DistillationTrainer`, Agarwal et al. 2024). The student answers each
question and learns the teacher's next-token distribution over its own answer
(generalised JSD; `stage.args.beta` 1, the default, is reverse KL). The teacher
must share the student's vocabulary (Qwen3-VL 4B and 2B do; Lingshu would need
GOLD, not built) and have the run's image settings and prompt, as it sees the
student's inputs; it is merged and frozen. The parent is optional (the base
model as student also works). As for the RL stages, no `val/loss`.

`QwenDistillationTrainer` works around a TRL 1.17.1 bug: the trainer re-pads
the prompts but keeps the processor's `mm_token_type_ids`, so Qwen3-VL's image
positions are misaligned on every row but the longest and the forward fails. They are
rebuilt from the image tokens, as GRPO does.

Smoke run (`qwen3-vl-4b` seed-0 final teacher, `qwen3-vl-2b` SFT final student,
batch 8 = 8 questions per step, 30 steps, 2026-11-03): ~2.4 s/step, 18.0 GB peak;
an epoch of PathVQA train is ~2,460 steps (~1.7 h). Loss went from 1.05 to ~0.3-0.7.
Full run: [Post-training results](#post-training-results-on-pathvqa).

### Online DPO

`stage: {name: online_dpo, parent: runs/<sft>/checkpoint-7371}` on the plain VQA
files: TRL's **experimental** `OnlineDPOTrainer` (`trl.experimental`, whose API
may change between releases; trl is pinned to 1.17.1). For each question the
model samples two answers (at most `eval.max_new_tokens`), `answer_reward`
scores both, the higher-scoring one is chosen (the first on a tie) and the DPO
loss is taken against the merged parent. Ties carry no real preference: when
both answers are the same text the loss gives no gradient, but two different
answers with equal scores still get pushed apart arbitrarily. No `val/loss`.

Smoke run (`qwen3-vl-2b` from its SFT final checkpoint, batch 8 = 8 questions x
2 answers per step, 30 steps, 2026-11-03): ~4.8 s/step including two
evaluations, **25.8 GB peak** (full-vocabulary log-probabilities over every
sequence, for the policy and the reference); an epoch of PathVQA train is
~2,460 steps (~3.3 h). Reward accuracy rose from 0.03 to 0.23; the KL to the
parent was noisy (2-28). Full run: [Post-training results](#post-training-results-on-pathvqa).

### Post-training results on PathVQA

Every stage from the `qwen3-vl-2b` seed-0 SFT final checkpoint (step 7371), one
epoch, LoRA rank 16 as for SFT, seed 0, no hyperparameter search
(2026-11-04, one RTX 5090). The SFT model has memorised PathVQA train, so the
stages train on PathVQA **validation** instead, split by image (no image in
both): 5,173 questions to train on and 1,086 held out (552 closed) for
`val/*` and checkpoint choice. Test (6,719 questions) is untouched. DPO and
KTO use 4 answers per question sampled from the SFT model (`sample`, ~6.6 min
for the 5,173): 275 of 2,573 closed and 2,027 of 2,600 open questions had a
wrong sample, against 12 of 504 closed on train. "best" is the checkpoint
with the highest `val/closed_acc`, "end" the last one.

| Stage | lr / batch | Checkpoint | closed_acc | open_em | open_f1 |
|---|---|---|---|---|---|
| SFT (the parent) | | step 7371 | 0.918 | 0.326 | 0.369 |
| `dpo` | 2e-5 / 8 pairs | best (step 100) | 0.922 | 0.311 | 0.353 |
| | | end (step 658) | 0.672 | 0.081 | 0.115 |
| `kto` | 2e-5 / 8 | best (step 100) | 0.919 | 0.321 | 0.367 |
| | | end (step 1093) | 0.919 | 0.127 | 0.137 |
| `distill` (4B seed-0 final teacher) | 5e-5 / 8 | best (step 450) | 0.917 | 0.330 | 0.376 |
| | | end (step 646) | 0.916 | **0.333** | **0.379** |
| `online_dpo` | 2e-5 / 8 | best (step 150) | 0.920 | 0.329 | 0.372 |
| | | end (step 647) | **0.924** | 0.326 | 0.372 |
| `grpo` | 1e-5 / 2 x 8 | best (step 1000) | 0.922 | 0.319 | 0.365 |
| | | end (step 2586) | 0.923 | 0.318 | 0.365 |
| `grpo`, `preset: gspo` | 1e-5 / 2 x 8 | best (step 1500) | 0.916 | 0.318 | 0.364 |
| | | end (step 2586) | 0.918 | 0.319 | 0.367 |
| `rloo` | 1e-5 / 2 x 8 | best = end (step 2586) | 0.923 | 0.329 | 0.373 |

| Stage | Time | Peak GPU memory |
|---|---|---|
| `dpo` | 34.5 min | 13.6 GB |
| `kto` | 63 min | 11.0 GB |
| `distill` | 20 min | 20.3 GB |
| `online_dpo` | 53 min | 28.3 GB |
| `grpo` / `gspo` | 82 min each | 12.9 GB |
| `rloo` | 115 min | 12.9 GB |

- **No stage clearly beats SFT.** Every checkpoint that did not degrade is
  within 0.6 points of SFT on closed accuracy and 0.8 on open EM (DPO's best:
  -1.5 open EM), about the seed-to-seed spread of the SFT runs (~1 point). The 4B
  teacher (0.933 / 0.353) stays ahead of every 2B student.
- **Offline DPO and KTO degrade at lr 2e-5.** Both peak at step 100 on val and
  fall after. DPO collapses on both question types (val closed 0.923 -> 0.617):
  on held-out val the gold answers' log-probability (-20.4) ends below the
  rejected samples' (-16.4), so the chosen answers are pushed down too. KTO
  keeps closed accuracy but its open answers turn into long, repeated text up
  to the 32-token limit ("microscopy" -> "an anaplastic anastomosing antral
  sub-arch of an antral antral ..."): nearly all undesirable samples are short
  wrong open answers, and nothing anchors the length. Untried: a lower lr, DPO's
  `preset: mpo` (adds an SFT loss on the gold answer).
- **The on-policy stages are stable but flat.** Distillation, online DPO, GRPO,
  GSPO and RLOO hold val and test at the SFT level from start to end.
  RLOO is the only one whose val open EM rose (0.328 -> 0.335); its test gain
  is +0.5 closed and +0.3 open EM. GRPO's training reward stays noisy
  (~0.5-0.86) with no upward trend: in most groups all 8 answers score the
  same and give no gradient.

## Export

```bash
python -m pathotrain.pathovlm.export runs/<name>/checkpoint-7371 exported/<name> --mpp 0.5
```

Writes:
- the base model with the adapter merged into its weights (bf16
  `model*.safetensors`, `config.json`);
- the processor with the image settings it was trained with, also in the layout
  transformers 4.x reads (`preprocessor_config.json`, `additional_special_tokens`), for
  servers pinned to it: vLLM 0.11 ships 4.57;
- `pathotrain.json`, the checkpoint's provenance: base model and revision, image
  settings, LoRA settings, prompt and git commit;
- `model_card.json`, the card patholamina's VLM reads. It holds the task
  `visual_question_answering`, `input.mpp` and `prompt` (`system`, `instruction`), the
  chat the model was trained with.

`--mpp` is required: it's the resolution patholamina reads slide crops at, and nothing in
VQA training records one. `--register NAME` (with `--mlflow-db FILE`, else
`MLFLOW_TRACKING_URI`) also logs the folder to MLflow and registers it, with the card at the
version's artifact root.

Loading it
needs transformers alone, no peft or pathotrain:

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model = AutoModelForImageTextToText.from_pretrained("exported/<name>")
processor = AutoProcessor.from_pretrained("exported/<name>")
```

Ask as in training: the question followed by the instruction in
`pathotrain.json` (`provenance.prompt.instruction`), greedy decoding. The
`checkpoint-N/` folder itself is the adapter alone (`adapter_config.json`,
`adapter_model.safetensors`), for serving several adapters over one base.

Checked on the `qwen3-vl-4b` final checkpoint: an 8.3 GB folder whose weights
equal the in-memory merge tensor for tensor, and whose answers on 512 test
questions equal `eval --adapter`'s run with the same batches. Answers can differ
for ~2% of questions when they are batched differently: in bf16, the padding in
a batch changes the numbers slightly. Quantized exports (FP8, AWQ, GGUF) are not
built yet; vLLM's own FP8 quantization at load time is scored below.

### Served by vLLM

The `qwen3-vl-2b` final checkpoint (step 7371), exported as above and served by vLLM
0.11 with `--quantization fp8` (weights quantized when it loads), scored on PathVQA test
(6,719 questions) through its chat API: the same prompt (image, question, instruction),
greedy, 32 new tokens, with `metrics.score`.

| Model | closed_acc | open_em | open_f1 | open_recall |
|---|---|---|---|---|
| `eval --adapter`, bf16 | 0.918 | 0.326 | 0.369 | 0.371 |
| vLLM, FP8 | 0.914 | 0.329 | 0.372 | 0.375 |

- The scores are level: the differences are under the seed-to-seed spread of the LoRA
  runs (0.3 points closed, 1 point open).
- The answers are not identical. vLLM gives the bf16 answer to 98% of closed
  questions (78 of 3,362 differ: 32 right only with vLLM, 46 only with bf16) and 66% of
  open ones (1,136 of 3,357 differ: 112 and 100). Most open answers that change are
  wrong either way.
- Not separated: how much of the change is FP8 and how much vLLM's own image
  preprocessing and batching.

## Design notes

- **TRL, not pathotrain's engine.** Supervised fine-tuning alone would fit
  either; DPO and GRPO (generation in the training loop, rewards, a reference
  model, vLLM) would be a large build on the engine, and TRL has them.
- **bf16 LoRA, not QLoRA.** The 2B and 4B models fit a 32 GB GPU with LoRA in
  bf16; quantization is for export (FP8, AWQ or GGUF, each re-scored on
  PathVQA test).
- **No Unsloth.** It would pin transformers and huggingface-hub to older
  versions for the whole workspace and patches them at import.

## Tests

```bash
uv run pytest packages/pathotrain/tests/test_pathovlm.py packages/pathotrain/tests/test_pathovlm_train.py packages/pathotrain/tests/test_vqa_dataloader.py
```

The collator tests use the real chat templates; they need the processors in
the Hugging Face cache (a few MB each, no weights) and skip otherwise. The
training test runs TRL end to end on CPU with SmolVLM2-500M's architecture
shrunk to ~3M parameters (random weights, real processor): checkpoints,
provenance, LoRA targets, CSV and MLflow logs, `eval --adapter`, and an export
that reloads with transformers alone and answers as the adapter does.
