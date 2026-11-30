"""Export a LoRA checkpoint written by :mod:`pathotrain.pathovlm.train` as a plain
Hugging Face model::

    python -m pathotrain.pathovlm.export runs/vqa01/checkpoint-7371 exported/vqa01 --mpp 0.5
    python -m pathotrain.pathovlm.export runs/vqa01/checkpoint-7371 exported/vqa01 --mpp 0.5 \\
        --register pathovlm --mlflow-db mlflow.db

Writes the base model with the adapter merged into its weights (bf16,
``model*.safetensors``, ``config.json``), the processor with the image settings
it was trained with, ``pathotrain.json`` (the checkpoint's provenance: base
model and revision, image settings, LoRA settings, prompt, git commit), and
``model_card.json`` for patholamina's VLM (served by vLLM): task
``visual_question_answering``, ``input.mpp`` (the resolution slide crops are read at,
``--mpp``: nothing in VQA training records one) and ``prompt`` (``system``,
``instruction``), the chat the model was trained with. ``--register NAME`` also logs the
folder to MLflow and registers it, with the card at the version's artifact root. Load it
anywhere with transformers alone, no peft, and ask as in training (the
instruction from ``pathotrain.json`` after the question)::

    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained("exported/vqa01")
    processor = AutoProcessor.from_pretrained("exported/vqa01")

The ``checkpoint-N/`` folder itself is the adapter alone (``adapter_config.json``,
``adapter_model.safetensors``) for serving many adapters over one base.
"""

import argparse
import json
from pathlib import Path

from peft import PeftModel
from torch import nn
from transformers import ProcessorMixin

from pathotrain import experiment
from pathotrain.pathovlm.models import load_vlm


def load_finetuned(checkpoint: str | Path) -> tuple[nn.Module, ProcessorMixin, dict]:
    """The pinned base model with ``checkpoint``'s adapter merged in (bf16, eval
    mode), the processor with its image settings, and its ``provenance.json``. A
    checkpoint trained from a ``parent`` checkpoint (e.g. DPO after SFT) is merged
    into its parent, merged in turn."""
    provenance = json.loads((Path(checkpoint) / "provenance.json").read_text())
    if provenance.get("parent"):
        model, processor, _ = load_finetuned(provenance["parent"])
    else:
        model, processor = load_vlm(provenance["model"], **provenance["image"])
    model = PeftModel.from_pretrained(model, str(checkpoint)).merge_and_unload()
    return model.eval(), processor, provenance


def model_card(provenance: dict, checkpoint: str | Path, mpp: float, name: str) -> dict:
    """patholamina's VLM card: the crop resolution ``mpp`` and the training prompt.

    Raises:
        ValueError: ``mpp`` is not positive.
    """
    if not mpp > 0:
        raise ValueError(f"mpp must be positive, got {mpp}")
    return {
        "schema_version": 1,
        "name": name,
        "version": "1",
        "task": "visual_question_answering",
        "framework": "transformers",
        "input": {"mpp": mpp},
        "prompt": provenance["prompt"],
        "provenance": {
            "base_model": provenance.get("base"),
            "adaptation": (provenance.get("adaptation") or {}).get("type"),
            "checkpoint": str(Path(checkpoint).resolve()),
            "git_commit": provenance.get("git_commit"),
        },
    }


def _legacy_layout(out: Path) -> None:
    """Also write the processor and tokenizer the way transformers 4.x reads them, for
    servers pinned to it (vLLM 0.11 ships 4.57): ``preprocessor_config.json`` and
    ``video_preprocessor_config.json`` from transformers 5's ``processor_config.json``,
    and ``extra_special_tokens`` as a list renamed to ``additional_special_tokens``."""
    processor_file = out / "processor_config.json"
    if processor_file.exists():
        config = json.loads(processor_file.read_text())
        for key, file in [
            ("image_processor", "preprocessor_config.json"),
            ("video_processor", "video_preprocessor_config.json"),
        ]:
            if key in config:
                sub = {**config[key], "processor_class": config.get("processor_class")}
                (out / file).write_text(json.dumps(sub, indent=2) + "\n")
    tokenizer_file = out / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_file.read_text())
    if isinstance(tokenizer.get("extra_special_tokens"), list):
        tokenizer["additional_special_tokens"] = tokenizer.pop("extra_special_tokens")
        tokenizer_file.write_text(json.dumps(tokenizer, indent=2) + "\n")


def export(
    checkpoint: str | Path,
    out_dir: str | Path,
    mpp: float,
    name: str | None = None,
    register: str | None = None,
    mlflow_db: str | Path | None = None,
) -> Path:
    """Write ``checkpoint`` merged into its base, with ``model_card.json``
    (:func:`model_card`, named ``name``, else ``register``, else ``pathovlm``), to the
    folder ``out_dir``; return it. With ``register``, also
    register the folder in MLflow under that name (``mlflow_db``, else
    ``MLFLOW_TRACKING_URI``)."""
    model, processor, provenance = load_finetuned(checkpoint)
    card = model_card(
        provenance, checkpoint, mpp, name or register or "pathovlm"
    )  # fail before writing
    out = Path(out_dir)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    _legacy_layout(out)
    record = {"provenance": provenance, "checkpoint": str(Path(checkpoint).resolve())}
    (out / "pathotrain.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / experiment.CARD_FILE).write_text(json.dumps(card, indent=2) + "\n")
    if register is not None:
        experiment.register_folder(out, register, "pathovlm", mlflow_db)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", help="checkpoint-N folder written by pathovlm.train")
    parser.add_argument("output", help="the folder to write the model to")
    parser.add_argument(
        "--mpp", type=float, required=True, help="resolution slide crops are read at (µm/px)"
    )
    parser.add_argument("--name", help="the card's model name (default: --register, else pathovlm)")
    parser.add_argument("--register", help="also register the folder in MLflow under this name")
    parser.add_argument("--mlflow-db", help="MLflow SQLite file (default: MLFLOW_TRACKING_URI)")
    args = parser.parse_args(argv)
    print(export(args.checkpoint, args.output, args.mpp, args.name, args.register, args.mlflow_db))


if __name__ == "__main__":
    main()
