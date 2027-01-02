import csv
import itertools
import json
from types import SimpleNamespace

import mlflow
import optuna
import pytest
import torch
from loguru import logger
from torch.utils.data import DataLoader, TensorDataset

from pathotrain.engine import (
    CSVLogger,
    EarlyStopping,
    MLflowLogger,
    ModelCheckpoint,
    Trainer,
    TrainerConfig,
    dump_config,
    flatten,
    load_config,
    load_trainable_state,
    sweep,
)
from pathotrain.segmentation import SegmentationTask, build_model

CPU = {"accelerator": "cpu", "devices": 1, "precision": "32-true", "log_every": 1}


def _loader():
    # Learnable toy task: class 1 wherever the red channel is bright, 255 border ignored.
    # 8x8 px blocks: the U-Net's first stage downsamples, so pixel noise is not learnable.
    image = torch.rand(16, 3, 4, 4).repeat_interleave(8, 2).repeat_interleave(8, 3)
    mask = (image[:, 0] > 0.5).long()
    mask[:, 0] = 255
    return DataLoader(TensorDataset(image, mask), batch_size=4)


def _task(lr=1e-2):
    model = build_model(
        "smp:unet",
        2,
        encoder_name="resnet18",
        encoder_weights=None,
        encoder_depth=3,
        decoder_channels=(32, 16, 8),
    )
    return SegmentationTask(model, num_classes=2, lr=lr, class_names=["background", "tumor"])


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow stores artifacts in ./mlruns
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    return mlflow.MlflowClient(uri)


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_fit_logs_checkpoints_and_resumes(tmp_path, tracking):
    torch.manual_seed(0)
    checkpoint = ModelCheckpoint(tmp_path, log_artifact=True)
    trainer = Trainer(
        TrainerConfig(max_epochs=3, accumulate=2, grad_clip=1.0, **CPU),
        callbacks=[checkpoint, EarlyStopping(patience=5)],
        loggers=[MLflowLogger(run_name="fit")],
    )
    metrics = trainer.fit(_task(), _loader(), _loader(), hparams={"arch": "smp:unet"})

    assert set(metrics) == {
        "val/iou_background",
        "val/iou_tumor",
        "val/miou",
        "val/miou_fg",
        "val/loss",
    }
    assert metrics["val/miou_fg"] == metrics["val/iou_tumor"]  # background left out
    assert trainer.step == 3 * 2  # 4 batches, 2 per optimizer step

    best = torch.load(tmp_path / "best.ckpt", weights_only=False)
    last = torch.load(tmp_path / "last.ckpt", weights_only=False)
    assert "optimizer" not in best and best["value"] == checkpoint.best
    assert best["epoch"] == checkpoint.best_epoch and best["monitor"] == "val/miou"
    assert {"optimizer", "callbacks"} <= last.keys()
    summary = json.loads((tmp_path / "best.json").read_text())
    assert summary["metrics"].keys() == metrics.keys()
    assert summary["metrics"]["val/miou"] == summary["value"]
    assert all(summary[k] == best[k] for k in ("monitor", "value", "epoch", "step"))
    _task().model.load_state_dict(best["model"])  # plain keys, loads without Fabric

    (run,) = tracking.search_runs([tracking.get_experiment_by_name("pathotrain").experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.params["arch"] == "smp:unet" and "val/miou" in run.data.metrics
    assert "val/loss" in run.data.metrics
    assert run.data.metrics["best/val/miou"] == checkpoint.best
    assert run.data.params["best_checkpoint"] == str(tmp_path / "best.ckpt")
    assert [a.path for a in tracking.list_artifacts(run.info.run_id)] == ["best.ckpt"]

    # Resuming restores the best value, so the first new epoch must beat it to replace best.ckpt.
    restored = ModelCheckpoint(tmp_path)
    resumed = Trainer(TrainerConfig(max_epochs=3, **CPU), callbacks=[restored, EarlyStopping()])
    resumed.fit(_task(), _loader(), _loader(), ckpt_path=tmp_path / "last.ckpt")
    assert (restored.best, restored.best_epoch) == (checkpoint.best, checkpoint.best_epoch)
    assert resumed.callbacks[1].state_dict() == trainer.callbacks[1].state_dict()

    longer = Trainer(TrainerConfig(max_epochs=4, **CPU))
    longer.fit(_task(), _loader(), _loader(), ckpt_path=tmp_path / "last.ckpt")
    assert (longer.epoch, longer.step) == (4, 3 * 2 + 4)
    # The lr follows the 4-epoch schedule from the resumed step, not the old 3-epoch one.
    fresh, schedule = _task().configure_optimizers(4 * 4, 4)
    for _ in range(longer.step):
        fresh.step()
        schedule.step()
    assert longer.optimizer.param_groups[0]["lr"] == pytest.approx(fresh.param_groups[0]["lr"])


@pytest.mark.parametrize("warmup_epochs", [0, 1])
def test_resumed_lr_matches_an_uninterrupted_run(tmp_path, warmup_epochs):
    class StopAt:
        def __init__(self, epoch):
            self.epoch = epoch

        def on_epoch_end(self, trainer):
            trainer.should_stop = trainer.epoch == self.epoch

    def lrs(name, stop=None, ckpt_path=None):
        task = SegmentationTask(torch.nn.Conv2d(3, 2, 1), 2, warmup_epochs=warmup_epochs)
        csv_logger = CSVLogger(tmp_path / name)
        Trainer(
            TrainerConfig(max_epochs=6, **{**CPU, "log_interval": "step"}),
            callbacks=[ModelCheckpoint(tmp_path / name), StopAt(stop)],
            loggers=[csv_logger],
        ).fit(task, _loader(), ckpt_path=ckpt_path)
        rows = _rows(f"{csv_logger.log_dir}/metrics.csv")
        return [float(r["train/lr"]) for r in rows if r.get("train/lr")]

    full = lrs("full")
    first = lrs("first", stop=3)
    resumed = lrs("resumed", ckpt_path=tmp_path / "first/last.ckpt")
    assert len(resumed) == 3 * 4
    assert first + resumed == pytest.approx(full)


@pytest.mark.parametrize(("interval", "rows"), [("epoch", 2), ("step", 2 * 4 + 2)])
def test_csv_logger_writes_epoch_or_step_rows(tmp_path, interval, rows):
    csv_logger = CSVLogger(tmp_path)
    cfg = TrainerConfig(max_epochs=2, **{**CPU, "log_interval": interval})
    Trainer(cfg, callbacks=[ModelCheckpoint(tmp_path / "ckpt")], loggers=[csv_logger]).fit(
        _task(), _loader(), _loader()
    )
    metrics = _rows(f"{csv_logger.log_dir}/metrics.csv")
    assert len(metrics) == rows + 1  # plus the best/ row at the end
    epoch_rows = [r for r in metrics if r["val/miou"]]
    step_rows = [r for r in metrics if not r["val/miou"] and not r["best/val/miou"]]
    assert [r["epoch"] for r in epoch_rows] == ["1", "2"]
    assert all(r["val/loss"] for r in epoch_rows)
    assert len(step_rows) == rows - 2
    # Train loss and lr are logged once: per epoch, or per step.
    train_rows = epoch_rows if interval == "epoch" else step_rows
    assert all(r["train/loss"] and r["train/lr"] for r in train_rows)
    assert not any(r["train/loss"] for r in metrics if r not in train_rows)
    hparams = {r["name"]: r["value"] for r in _rows(f"{csv_logger.log_dir}/hparams.csv")}
    assert hparams["log_interval"] == interval and hparams["best_checkpoint"].endswith("best.ckpt")


def test_training_learns_toy_task():
    torch.manual_seed(0)
    metrics = Trainer(TrainerConfig(max_epochs=10, **CPU)).fit(_task(), _loader(), _loader())
    assert metrics["val/miou"] > 0.7


def test_early_stopping_waits_patience_validations():
    trainer = SimpleNamespace(should_stop=False, epoch=0)
    stop = EarlyStopping(monitor="val/miou", patience=2)
    logs = []
    sink = logger.add(logs.append, format="{message}")
    for miou, expected in [(0.5, False), (0.4, False), (0.6, False), (0.6, False), (0.1, True)]:
        trainer.epoch += 1
        stop.on_validation_end(trainer, {"val/miou": miou})
        assert trainer.should_stop is expected
        assert len(logs) == expected  # says why only when it stops
    logger.remove(sink)
    assert "epoch 5: val/miou has not improved for 2 validations (best 0.6)" in logs[0]


def test_hook_before_optimizer_step_sees_the_gradients():
    class Frozen(SegmentationTask):
        calls = 0

        def on_before_optimizer_step(self):  # e.g. DINO's last-layer freeze
            self.calls += 1
            for p in self.model.parameters():
                p.grad = None

    torch.manual_seed(0)
    base = _task()
    task = Frozen(base.model, num_classes=2, lr=1e-2)
    before = [p.detach().clone() for p in task.model.parameters()]
    Trainer(TrainerConfig(max_epochs=2, accumulate=2, **CPU)).fit(task, _loader())
    assert task.calls == 2 * 2  # 4 batches, 2 per optimizer step
    assert all(torch.equal(a, b) for a, b in zip(before, task.model.parameters(), strict=True))


def _frozen_encoder_task():
    torch.manual_seed(0)  # the same frozen encoder every time, as a pinned pretrained base
    task = _task()
    task.model.encoder.requires_grad_(False)
    task.checkpoint_trainable_only = True
    return task


def test_trainable_only_checkpoints_reload_onto_the_frozen_base(tmp_path):
    task = _frozen_encoder_task()
    checkpoint = ModelCheckpoint(tmp_path)
    Trainer(TrainerConfig(max_epochs=2, **CPU), callbacks=[checkpoint]).fit(
        task, _loader(), _loader()
    )
    best = torch.load(tmp_path / "best.ckpt", weights_only=True)["model"]
    full = task.model.state_dict()
    frozen = {n for n, p in task.model.named_parameters() if not p.requires_grad}
    assert frozen and not frozen & best.keys() and best.keys() < full.keys()
    assert "encoder.bn1.running_mean" in best  # buffers move in training, so they are kept

    last = torch.load(tmp_path / "last.ckpt", weights_only=True)["model"]
    rebuilt = _frozen_encoder_task().model.eval()
    load_trainable_state(rebuilt, last)
    x = _loader().dataset.tensors[0][:2]
    assert torch.equal(rebuilt(x), task.model.eval()(x))

    resumed = Trainer(TrainerConfig(max_epochs=3, **CPU))
    resumed.fit(_frozen_encoder_task(), _loader(), ckpt_path=tmp_path / "last.ckpt")
    assert resumed.epoch == 3

    with pytest.raises(KeyError, match="missing"):
        load_trainable_state(_frozen_encoder_task().model, {})
    with pytest.raises(KeyError, match="unexpected"):
        load_trainable_state(_frozen_encoder_task().model, {**last, "nope": torch.zeros(1)})


def test_val_every_validates_every_n_epochs_and_the_last(monkeypatch):
    trainer = Trainer(TrainerConfig(max_epochs=5, val_every=2, **CPU))
    epochs = []
    monkeypatch.setattr(trainer, "validate", lambda loader: epochs.append(trainer.epoch) or {})
    trainer.fit(_task(), _loader(), _loader())
    assert epochs == [2, 4, 5]
    with pytest.raises(ValueError, match="val_every"):
        TrainerConfig(val_every=0)


def test_callbacks_skip_validations_without_their_monitor(tmp_path):
    trainer = SimpleNamespace(should_stop=False, epoch=1, fabric=SimpleNamespace(loggers=[]))
    stop = EarlyStopping(monitor="probe/acc", patience=1)
    checkpoint = ModelCheckpoint(tmp_path, monitor="probe/acc")
    for _ in range(3):  # epochs without the probe neither stop nor save
        stop.on_validation_end(trainer, {"val/loss": 1.0})
        checkpoint.on_validation_end(trainer, {"val/loss": 1.0})
    assert not trainer.should_stop and checkpoint.best is None
    checkpoint.on_fit_end(trainer)  # warns that no best.ckpt was written


def test_best_json_follows_the_best_validation_only(tmp_path):
    trainer = SimpleNamespace(
        epoch=0, step=0, save=lambda *a, **k: None, fabric=SimpleNamespace(is_global_zero=True)
    )
    checkpoint = ModelCheckpoint(tmp_path)
    for miou in (0.5, 0.7, 0.6):
        trainer.epoch, trainer.step = trainer.epoch + 1, trainer.step + 10
        checkpoint.on_validation_end(trainer, {"val/miou": miou, "val/iou_rare": float("nan")})
    assert json.loads((tmp_path / "best.json").read_text()) == {
        "monitor": "val/miou",
        "value": 0.7,
        "epoch": 2,
        "step": 20,
        "metrics": {"val/miou": 0.7, "val/iou_rare": None},  # valid JSON: no NaN
    }


def test_fit_stores_checkpoint_extra_and_takes_a_sampler(tmp_path, tracking):
    from torch.utils.data import RandomSampler

    from pathotrain import experiment

    config = tmp_path / "config.yaml"
    config.write_text("name: exp")
    cfg = {"name": "exp", "output_dir": str(tmp_path / "run"), "trainer": {"max_epochs": 2, **CPU}}
    data = _loader().dataset
    experiment.fit(
        cfg,
        _task(),
        data,
        data,
        config,
        checkpoint_extra={"provenance": {"git_commit": "abc"}},
        train_sampler=RandomSampler(data, num_samples=8),
        batch_size=4,
    )
    for name in ("best.ckpt", "last.ckpt"):
        ckpt = torch.load(tmp_path / "run/checkpoints" / name, weights_only=False)
        assert ckpt["provenance"] == {"git_commit": "abc"} and ckpt["config"] == cfg
    assert ckpt["step"] == 2 * 2  # 8 samples of 16 per epoch, batches of 4


def test_bad_log_interval_rejected():
    with pytest.raises(ValueError, match="log_interval"):
        TrainerConfig(log_interval="batch")


def _objective(trial, callbacks, loggers):
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    trainer = Trainer(TrainerConfig(max_epochs=2, **CPU), callbacks=callbacks, loggers=loggers)
    return trainer.fit(_task(lr), _loader(), _loader(), hparams=trial.params)["val/miou"]


def test_sweep_runs_trials_as_child_runs_and_prunes(tmp_path, tracking):
    done = sweep(
        _objective, 2, "toy", pruner=optuna.pruners.NopPruner(), csv_path=tmp_path / "trials.csv"
    )
    # mIoU never reaches 2, so this pruner stops every trial at its first report.
    pruned = sweep(_objective, 1, "toy-pruned", pruner=optuna.pruners.ThresholdPruner(lower=2.0))
    assert [t.state.name for t in done.trials] == ["COMPLETE", "COMPLETE"]
    assert [t.state.name for t in pruned.trials] == ["PRUNED"]
    assert not list(tmp_path.rglob("*.ckpt"))  # no weights by default

    trials = _rows(tmp_path / "trials.csv")
    assert [r["number"] for r in trials] == ["0", "1"]
    assert [float(r["lr"]) for r in trials] == [t.params["lr"] for t in done.trials]
    assert [float(r["value"]) for r in trials] == [t.value for t in done.trials]

    exp = tracking.get_experiment_by_name("pathotrain").experiment_id
    runs = tracking.search_runs([exp])
    parents = {
        r.info.run_id: r.info.run_name for r in runs if "mlflow.parentRunId" not in r.data.tags
    }
    children = sorted(
        (parents[r.data.tags["mlflow.parentRunId"]], r.info.status)
        for r in runs
        if "mlflow.parentRunId" in r.data.tags
    )
    assert children == [("toy", "FINISHED"), ("toy", "FINISHED"), ("toy-pruned", "KILLED")]
    assert all(r.info.status == "FINISHED" for r in runs if r.info.run_id in parents)


def test_sweep_checkpoints_each_trial_when_asked(tmp_path, tracking):
    sweep(_objective, 2, "toy", checkpoint_dir=tmp_path / "ckpt")
    assert sorted(p.parent.name for p in (tmp_path / "ckpt").rglob("best.ckpt")) == [
        "trial-0",
        "trial-1",
    ]


def test_sweep_logs_to_mlflow_db(tmp_path, tracking):
    db = tmp_path / "project/mlflow.db"
    sweep(_objective, 1, "toy", mlflow_db=db)
    client = mlflow.MlflowClient(f"sqlite:///{db}")
    runs = client.search_runs([client.get_experiment_by_name("pathotrain").experiment_id])
    assert sorted(r.info.run_name for r in runs) == ["toy", "trial-0"]
    assert all(r.info.artifact_uri.startswith(str(tmp_path / "project/mlruns")) for r in runs)


def test_config_round_trips_flattens_and_guards_existing_runs(tmp_path):
    cfg = {"name": "exp", "loss": {"name": "FocalLoss", "gamma": 2.0}, "classes": {"a b": 1}}
    path = dump_config(cfg, tmp_path / "run")
    assert load_config(path) == cfg
    assert dump_config(cfg, tmp_path / "run") == path  # same config again, e.g. resume
    with pytest.raises(FileExistsError):
        dump_config({**cfg, "name": "other"}, tmp_path / "run")
    assert flatten(cfg) == {
        "name": "exp",
        "loss.name": "FocalLoss",
        "loss.gamma": 2.0,
        "classes.a b": 1,
    }


@pytest.mark.parametrize("warmup_epochs", [0, 0.5, 2])
def test_warmup_ramps_to_lr_then_cosine_decays(warmup_epochs):
    task = SegmentationTask(torch.nn.Conv2d(3, 2, 1), 2, lr=1.0, warmup_epochs=warmup_epochs)
    optimizer, scheduler = task.configure_optimizers(total_steps=20, steps_per_epoch=2)
    lrs = []
    for _ in range(20):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    warmup = round(warmup_epochs * 2)
    expected_warmup = [(i + 1) / warmup for i in range(warmup)]
    assert lrs[:warmup] == pytest.approx(expected_warmup)
    decay = lrs[warmup:]
    assert decay[0] == pytest.approx(1.0) and all(a > b for a, b in itertools.pairwise(decay))
    assert lrs[-1] < 0.05


def test_warmup_must_leave_steps_to_decay():
    task = SegmentationTask(torch.nn.Conv2d(3, 2, 1), 2, warmup_epochs=10)
    with pytest.raises(ValueError, match="warmup"):
        task.configure_optimizers(total_steps=20, steps_per_epoch=2)


@pytest.mark.parametrize(("env", "on"), [(None, True), ("0", False), ("true", True)])
def test_importing_pathotrain_turns_on_mlflow_system_metrics(env, on):
    import os
    import subprocess
    import sys

    code = (
        "import pathotrain\n"
        "from mlflow.environment_variables import MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING as v\n"
        "print(v.get())"
    )
    environ = {k: v for k, v in os.environ.items() if k != "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"}
    if env is not None:  # the user's own setting wins
        environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = env
    out = subprocess.run(
        [sys.executable, "-c", code], env=environ, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == str(on)


def test_peak_gpu_memory_is_empty_off_cuda():
    from pathotrain.engine.trainer import peak_gpu_memory

    assert peak_gpu_memory(torch.device("cpu")) == {}


def test_fit_logs_flops_throughput_and_mfu_per_epoch(tmp_path):
    csv_logger = CSVLogger(tmp_path)
    cfg = TrainerConfig(max_epochs=2, **{**CPU, "accumulate": 2, "peak_tflops": 0.5})
    trainer = Trainer(cfg, loggers=[csv_logger])
    trainer.fit(_task(), _loader(), _loader())
    epochs = [r for r in _rows(f"{csv_logger.log_dir}/metrics.csv") if r["val/miou"]]
    assert len(epochs) == 2
    for r in epochs:
        # One optimizer step is two counted-size micro-batches.
        assert float(r["system/step_tflop"]) == pytest.approx(trainer.step_flops / 1e12)
        achieved = float(r["system/achieved_tflops"])
        assert achieved > 0 and float(r["system/mfu"]) == pytest.approx(achieved / 0.5)
    assert trainer.step_flops > 0


def test_flop_counter_matches_torchs():
    from torch.utils.flop_counter import FlopCounterMode

    from pathotrain.engine.trainer import FlopCounter

    nn = torch.nn
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.Flatten(), nn.LazyLinear(4))
    x = torch.randn(2, 3, 16, 16)
    model(x)  # materialise the lazy layer
    totals = []
    for mode in (FlopCounterMode(display=False), FlopCounter()):
        with mode:
            model(x).sum().backward()
        totals.append(mode.get_total_flops())
    assert totals[0] == totals[1] > 0


def test_throughput_without_a_peak_has_no_mfu():
    from pathotrain.engine.trainer import throughput

    out = throughput(2e12, steps=10, seconds=4.0)
    assert out == {"system/step_tflop": 2.0, "system/achieved_tflops": 5.0}


def test_val_loader_overrides_loader_for_validation_and_eval_only(tmp_path, tracking, monkeypatch):
    from pathotrain import experiment

    sizes = {}
    real = experiment.DataLoader

    def recording(dataset, **kwargs):
        sizes.setdefault("train" if "shuffle" in kwargs else "val", kwargs["batch_size"])
        return real(dataset, **kwargs)

    monkeypatch.setattr(experiment, "DataLoader", recording)
    config = tmp_path / "config.yaml"
    config.write_text("name: exp")
    cfg = {
        "name": "exp",
        "output_dir": str(tmp_path / "run"),
        "trainer": {"max_epochs": 1, **CPU},
        "loader": {"batch_size": 4},
    }
    data = _loader().dataset
    experiment.fit(cfg, _task(), data, data, config)
    assert sizes == {"train": 4, "val": 4}  # unset val_loader: loader for both

    sizes.clear()
    cfg |= {"output_dir": str(tmp_path / "run2"), "val_loader": {"batch_size": 8}}
    experiment.fit(cfg, _task(), data, data, config)
    assert sizes == {"train": 4, "val": 8}

    sizes.clear()
    experiment.evaluate(cfg, _task(), data, "test")
    assert sizes == {"val": 8}
