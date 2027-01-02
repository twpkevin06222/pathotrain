import csv

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import Dinov2Config, Dinov2Model

from pathotrain.engine import CSVLogger, ModelCheckpoint, Trainer, TrainerConfig
from pathotrain.segmentation import SegmentationTask, build_model

CPU = {"accelerator": "cpu", "devices": 1, "precision": "32-true"}


def _dinov2():
    config = Dinov2Config(
        hidden_size=16, num_hidden_layers=4, num_attention_heads=2, patch_size=14, image_size=56
    )
    return Dinov2Model(config)


def _vit_unet(**encoder_kwargs):
    torch.manual_seed(0)
    return build_model(
        "smp:unet",
        2,
        encoder_name=_dinov2(),
        encoder_kwargs={"channels": (8, 8, 16, 16), **encoder_kwargs},
        decoder_channels=(16, 16, 8, 8, 8),
    )


def _resnet_unet(**kwargs):
    torch.manual_seed(0)
    return build_model("smp:unet", 2, encoder_name="resnet18", encoder_weights=None, **kwargs)


def _loader():
    torch.manual_seed(0)
    return DataLoader(
        TensorDataset(torch.rand(4, 3, 64, 64), torch.randint(0, 2, (4, 64, 64))), batch_size=2
    )


@pytest.mark.parametrize(
    ("model", "prefix"),
    [
        (lambda: _vit_unet(freeze=False), "encoder.backbone."),
        (lambda: _vit_unet(adaptation={"type": "last_n", "n": 2}), "encoder.backbone."),
        (_resnet_unet, "encoder."),
    ],
)
def test_backbone_lr_scale_splits_every_trainable_weight_into_two_groups(model, prefix):
    model = model()
    task = SegmentationTask(model, 2, lr=1e-3, backbone_lr_scale=0.1, warmup_epochs=1)
    optimizer, scheduler = task.configure_optimizers(total_steps=10, steps_per_epoch=2)
    names = {id(p): n for n, p in model.named_parameters()}
    groups = {g["name"]: [names[id(p)] for p in g["params"]] for g in optimizer.param_groups}
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert sorted(groups["decoder"] + groups["backbone"]) == sorted(trainable)
    assert groups["backbone"] == [n for n in trainable if n.startswith(prefix)]
    for _ in range(6):  # through the warmup and into the cosine decay
        decoder, backbone = (g["lr"] for g in optimizer.param_groups)
        assert backbone == pytest.approx(decoder * 0.1)
        optimizer.step()
        scheduler.step()


def test_frozen_backbone_has_no_group():
    task = SegmentationTask(_vit_unet(), 2, backbone_lr_scale=0.1)
    optimizer, _ = task.configure_optimizers(total_steps=10, steps_per_epoch=2)
    assert [g["name"] for g in optimizer.param_groups] == ["decoder"]


def test_default_scale_keeps_the_single_group_of_every_weight():
    task = SegmentationTask(_vit_unet(), 2)
    optimizer, _ = task.configure_optimizers(total_steps=10, steps_per_epoch=2)
    (group,) = optimizer.param_groups
    # Frozen weights included: earlier last.ckpt files hold this group.
    assert len(group["params"]) == len(list(task.model.parameters())) and "name" not in group


def test_group_lrs_are_logged_and_survive_a_resume(tmp_path):
    def run(name, epochs, **kwargs):
        task = SegmentationTask(_vit_unet(freeze=False), 2, lr=1e-3, backbone_lr_scale=0.1)
        csv_logger = CSVLogger(tmp_path / name)
        trainer = Trainer(
            TrainerConfig(max_epochs=epochs, **CPU),
            callbacks=[ModelCheckpoint(tmp_path / name)],
            loggers=[csv_logger],
        )
        trainer.fit(task, _loader(), **kwargs)
        with open(f"{csv_logger.log_dir}/metrics.csv", newline="") as f:
            return [r for r in csv.DictReader(f) if r["train/lr"]]

    run("first", 2)
    (row,) = run("resumed", 3, ckpt_path=tmp_path / "first/last.ckpt")[:1]
    assert row["train/lr"] == row["lr/decoder"]
    assert float(row["lr/backbone"]) == pytest.approx(float(row["lr/decoder"]) * 0.1)
    full = run("full", 4)
    resumed = run("longer", 4, ckpt_path=tmp_path / "first/last.ckpt")
    assert [float(r["lr/backbone"]) for r in resumed] == pytest.approx(
        [float(r["lr/backbone"]) for r in full[2:]]
    )


def test_bad_backbone_lr_scale_is_rejected():
    with pytest.raises(ValueError, match="must be > 0"):
        SegmentationTask(_resnet_unet(), 2, backbone_lr_scale=0)
    with pytest.raises(ValueError, match="needs a model with an encoder"):
        SegmentationTask(torch.nn.Conv2d(3, 2, 1), 2, backbone_lr_scale=0.1)
