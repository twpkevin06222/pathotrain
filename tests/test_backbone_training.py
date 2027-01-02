import copy
import csv

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import Dinov2Config, Dinov2Model, Sam3ViTConfig, Sam3ViTModel

from pathotrain.engine import CSVLogger, ModelCheckpoint, Trainer, TrainerConfig
from pathotrain.pathofm.sam3 import Sam3Backbone
from pathotrain.segmentation import SegmentationTask, build_model
from pathotrain.segmentation.encoders import trainable_summary

CPU = {"accelerator": "cpu", "devices": 1, "precision": "32-true"}


def _dinov2():
    config = Dinov2Config(
        hidden_size=16, num_hidden_layers=4, num_attention_heads=2, patch_size=14, image_size=56
    )
    return Dinov2Model(config)


def _sam3():
    config = Sam3ViTConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        image_size=56,
        pretrain_image_size=56,
        patch_size=14,
        window_size=2,
        global_attn_indexes=[3],
    )
    return Sam3Backbone(Sam3ViTModel(config))


def _vit_unet(backbone=_dinov2, **encoder_kwargs):
    torch.manual_seed(0)
    return build_model(
        "smp:unet",
        2,
        encoder_name=backbone(),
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


def _changed(model):
    """Train one epoch; return the names of all entries and of those that changed."""
    before = copy.deepcopy(model.state_dict())
    Trainer(TrainerConfig(max_epochs=1, **CPU)).fit(SegmentationTask(model, 2), _loader())
    return before.keys(), {
        k for k, v in model.state_dict().items() if not torch.equal(v, before[k])
    }


@pytest.mark.parametrize(
    ("backbone", "blocks", "norm"),
    [(_dinov2, "encoder.layer", ["layernorm"]), (_sam3, "vit.layers", [])],
)
def test_last_n_trains_only_the_last_blocks(backbone, blocks, norm):
    model = _vit_unet(backbone, adaptation={"type": "last_n", "n": 2})
    trained = tuple(f"encoder.backbone.{m}." for m in (f"{blocks}.2", f"{blocks}.3", *norm))
    weights = [n for n, _ in model.named_parameters() if n.startswith("encoder.backbone.")]
    _, changed = _changed(model)
    assert {n for n in weights if n in changed} == {n for n in weights if n.startswith(trained)}
    with pytest.raises(ValueError, match="last_n needs n in 1..4"):
        _vit_unet(backbone, adaptation={"type": "last_n", "n": 5})


def test_frozen_cnn_encoder_keeps_its_weights_and_batchnorm_statistics():
    model = _resnet_unet(encoder_kwargs={"freeze": True}).train()
    assert not any(m.training for m in model.encoder.modules()) and model.decoder.training
    assert not copy.deepcopy(model).train().encoder.training
    names, changed = _changed(model)
    assert not any(n.startswith("encoder.") for n in changed)
    assert {n for n, p in model.named_parameters() if p.requires_grad} <= changed
    # The same state dict as an unfrozen encoder's, so checkpoints load into either.
    assert names == _resnet_unet().state_dict().keys()


def test_cnn_encoders_train_by_default_and_refuse_vit_options():
    assert all(p.requires_grad for p in _resnet_unet(encoder_kwargs=None).parameters())
    with pytest.raises(ValueError, match="adaptation.*resnet18 takes only freeze"):
        _resnet_unet(encoder_kwargs={"adaptation": {"type": "last_n", "n": 1}})


def test_trainable_summary_counts_backbone_and_decoder():
    model = _vit_unet()
    backbone = sum(p.numel() for p in model.encoder.backbone.parameters())
    rest = sum(p.numel() for p in model.parameters()) - backbone
    assert trainable_summary(model) == f"backbone 0 of {backbone:,}, decoder {rest:,} of {rest:,}"
    assert trainable_summary(torch.nn.Conv2d(3, 2, 1)) == "backbone 0 of 0, decoder 8 of 8"
