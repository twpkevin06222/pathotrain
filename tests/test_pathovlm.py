import pickle
from pathlib import Path

import pytest
from PIL import Image

from pathotrain.pathovlm import VLMS, VQACollator, load_processor
from pathotrain.pathovlm.collate import IGNORE
from pathotrain.pathovlm.metrics import normalize, score, yes_no


def _processor(name):
    try:  # tokenizer, chat template and image settings only: a few MB, no weights
        return load_processor(name, local_files_only=True)
    except OSError:
        pytest.skip(f"{name}'s processor is not in the Hugging Face cache")


SAMPLES = [
    {
        "image": Image.new("RGB", (792, 528), "pink"),
        "question": "is this a carcinoma?",
        "answer": "yes",
        "type": "closed",
    },
    {
        "image": Image.new("RGB", (300, 200), "red"),
        "question": "what is present?",
        "answer": "necrosis of the liver",
        "type": "open",
    },
]
END = {"qwen3-vl-2b": "<|im_end|>\n", "smolvlm2-500m": "<end_of_utterance>\n"}


@pytest.mark.parametrize("name", ["qwen3-vl-2b", "smolvlm2-500m"])
def test_only_the_answer_and_its_end_of_turn_are_trained_on(name):
    processor = _processor(name)
    batch = VQACollator(processor, system="You are a pathologist.")(SAMPLES)

    labels, ids = batch["labels"], batch["input_ids"]
    assert labels.shape == ids.shape and "pixel_values" in batch
    for i, sample in enumerate(SAMPLES):
        trained = labels[i][labels[i] != IGNORE]
        assert (
            processor.tokenizer.decode(trained).strip() == f"{sample['answer']}{END[name]}".strip()
        )
        kept = labels[i] != IGNORE
        assert (labels[i][kept] == ids[i][kept]).all()
    assert (labels[batch["attention_mask"] == 0] == IGNORE).all()  # padding
    assert "pathologist" in processor.tokenizer.decode(ids[0])


@pytest.mark.parametrize("name", ["qwen3-vl-2b", "smolvlm2-500m"])
def test_generation_batches_are_left_padded_prompts_with_their_answers(name):
    processor = _processor(name)
    batch = VQACollator(processor, generation=True)(SAMPLES)

    assert "labels" not in batch and batch["answers"] == ["yes", "necrosis of the liver"]
    assert batch["types"] == ["closed", "open"]
    assert (batch["attention_mask"][:, -1] == 1).all()  # prompts end together
    assert "necrosis" not in processor.tokenizer.decode(batch["input_ids"][1])
    assert processor.tokenizer.padding_side == "right"  # the caller's processor is untouched


def test_image_settings_cap_qwen_tokens_and_keep_smolvlm_to_one_image():
    big = [{**SAMPLES[0], "image": Image.new("RGB", (2048, 2048))}]
    qwen = VQACollator(_processor("qwen3-vl-2b"))(big)
    assert (qwen["image_grid_thw"][0].prod() / 4) <= 1024  # 2 x 2 patches per token
    smol = VQACollator(_processor("smolvlm2-500m"))(big)
    assert smol["pixel_values"].shape[1] == 1  # no sub-images
    split = VQACollator(_processor_with("smolvlm2-500m", do_image_splitting=True))(big)
    assert split["pixel_values"].shape[1] > 1


def _processor_with(name, **image):
    _processor(name)  # skips when not cached
    return load_processor(name, local_files_only=True, **image)


def test_collator_pickles_for_dataloader_workers():
    collator = pickle.loads(pickle.dumps(VQACollator(_processor("smolvlm2-500m"))))
    assert collator(SAMPLES)["labels"].shape[0] == 2


def test_registry_rejects_unknown_models_and_pins_revisions():
    assert all(len(v.revision) == 40 for v in VLMS.values())
    with pytest.raises(ValueError, match="unknown VLM"):
        load_processor("qwen9-vl")


def test_instruction_follows_every_question_in_training_and_generation():
    processor = _processor("smolvlm2-500m")
    for generation in (False, True):
        batch = VQACollator(processor, generation=generation, instruction="Answer briefly.")(
            SAMPLES
        )
        text = processor.tokenizer.decode(batch["input_ids"][1])
        assert "what is present?\nAnswer briefly." in text


def test_scores_parse_yes_no_and_normalise_open_answers():
    preds = ["Yes, the image shows a carcinoma.", "no", "maybe", "The Liver.", "necrosis of kidney"]
    golds = ["yes", "yes", "no", "liver", "necrosis of the liver"]
    types = ["closed", "closed", "closed", "open", "open"]
    s = score(preds, golds, types)
    assert s["n_closed"] == 3 and s["n_open"] == 2
    assert s["closed_acc"] == pytest.approx(1 / 3) and s["closed_parsed"] == pytest.approx(2 / 3)
    assert s["open_em"] == 0.5  # "The Liver." == "liver"; articles and punctuation dropped
    # "necrosis of kidney" vs "necrosis of liver": 2 of 3 tokens each way
    assert s["open_f1"] == pytest.approx((1 + 2 / 3) / 2)
    assert s["open_recall"] == pytest.approx((1 + 2 / 3) / 2)
    assert normalize("  An  Oral-cavity! ") == "oral cavity"
    assert yes_no("Not sure; no.") == "no" and yes_no("unknown") is None
    assert score(["yes"], ["yes"], ["closed"]).keys() == {
        "n_closed",
        "n_open",
        "closed_acc",
        "closed_parsed",
    }


def test_export_writes_the_card_patholamina_reads_and_registers_it(monkeypatch, tmp_path):
    import json

    from mlflow import MlflowClient
    from mlflow.artifacts import load_text

    from pathotrain.engine.logger import sqlite_store
    from pathotrain.pathovlm import export as pathovlm_export

    class Saves:
        def save_pretrained(self, out):
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / "config.json").write_text("{}")

    class SavesV5Processor(Saves):  # transformers 5's layout, which vLLM's 4.x can't read
        def save_pretrained(self, out):
            super().save_pretrained(out)
            processor = {"image_processor": {"size": {"longest_edge": 9}}, "processor_class": "P"}
            (Path(out) / "processor_config.json").write_text(json.dumps(processor))
            tokenizer = {"extra_special_tokens": ["<|im_start|>"]}
            (Path(out) / "tokenizer_config.json").write_text(json.dumps(tokenizer))

    provenance = {
        "model": "qwen3-vl-2b",
        "base": "Qwen/Qwen3-VL-2B-Instruct@abc",
        "adaptation": {"type": "lora", "rank": 16},
        "prompt": {"system": None, "instruction": "Answer briefly."},
        "git_commit": "deadbeef",
    }
    monkeypatch.setattr(
        pathovlm_export,
        "load_finetuned",
        lambda checkpoint: (Saves(), SavesV5Processor(), provenance),
    )
    with pytest.raises(ValueError, match="mpp"):
        pathovlm_export.export(tmp_path / "ckpt", tmp_path / "bad", mpp=0)
    assert not (tmp_path / "bad").exists()  # nothing written before the check
    db = tmp_path / "mlflow.db"
    out = pathovlm_export.export(
        tmp_path / "ckpt", tmp_path / "out", mpp=0.5, register="pathovlm", mlflow_db=db
    )
    card = json.loads((out / "model_card.json").read_text())
    assert card["name"] == "pathovlm" and card["task"] == "visual_question_answering"
    assert card["input"] == {"mpp": 0.5} and card["prompt"] == provenance["prompt"]
    assert card["provenance"]["base_model"] == "Qwen/Qwen3-VL-2B-Instruct@abc"
    assert (out / "pathotrain.json").is_file()
    image = json.loads((out / "preprocessor_config.json").read_text())
    assert image == {"size": {"longest_edge": 9}, "processor_class": "P"}
    tokenizer = json.loads((out / "tokenizer_config.json").read_text())
    assert tokenizer == {"additional_special_tokens": ["<|im_start|>"]}

    client = MlflowClient(sqlite_store(db)["tracking_uri"])
    uri = client.get_model_version_download_uri("pathovlm", "1")
    assert json.loads(load_text(f"{uri}/model_card.json")) == card
