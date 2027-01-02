"""Trainer callbacks. Each runs on every rank; validation metrics are already
synced across ranks, so every rank takes the same decision. A validation without
a callback's ``monitor`` (e.g. a metric the task reports only every few epochs)
is skipped by it."""

import json
import math
from pathlib import Path

import optuna
from loguru import logger


def _improved(value: float, best: float | None, mode: str) -> bool:
    if math.isnan(value):
        return False
    return best is None or (value > best if mode == "max" else value < best)


def write_best(
    path: Path, monitor: str, epoch: float, step: int, metrics: dict[str, float]
) -> None:
    """Write ``best.json``: where the best checkpoint was reached and all of that
    validation's metrics (null where undefined: JSON has no NaN)."""
    values = {k: float(v) if math.isfinite(v) else None for k, v in metrics.items()}
    best = {"monitor": monitor, "value": values[monitor], "epoch": epoch, "step": step}
    path.write_text(json.dumps({**best, "metrics": values}, indent=2) + "\n")


class ModelCheckpoint:
    """Keep ``best.ckpt`` (weights only) at the best ``monitor`` value, with
    ``best.json`` (its epoch, step and validation metrics) beside it, and
    ``last.ckpt`` (full state, for resuming) after every epoch.

    ``mode`` is ``"max"`` or ``"min"``. The best value and epoch are saved in
    ``last.ckpt``, so a resumed run keeps comparing against the true best. At
    the end of training the best value, epoch and path are logged to every
    logger; with ``log_artifact=True`` ``best.ckpt`` is also uploaded to loggers
    that store files (:class:`MLflowLogger`). A ``config`` (e.g. the experiment's
    YAML as a dict) is stored in both files under ``"config"``, so a checkpoint
    says how to rebuild its model; ``extra`` entries (e.g. ``{"provenance": ...}``,
    which may change on resume, unlike the config) are stored beside it.
    """

    def __init__(
        self,
        dirpath: str | Path,
        monitor: str = "val/miou",
        mode: str = "max",
        log_artifact: bool = False,
        config: dict | None = None,
        extra: dict | None = None,
    ) -> None:
        self.dirpath = Path(dirpath)
        self.extra = {**(extra or {}), **({} if config is None else {"config": config})}
        self.monitor = monitor
        self.mode = mode
        self.log_artifact = log_artifact
        self.best: float | None = None
        self.best_epoch: int | None = None

    @property
    def best_path(self) -> Path:
        return self.dirpath / "best.ckpt"

    def on_validation_end(self, trainer, metrics: dict[str, float]) -> None:
        if self.monitor in metrics and _improved(metrics[self.monitor], self.best, self.mode):
            self.best, self.best_epoch = metrics[self.monitor], trainer.epoch
            trainer.save(
                self.best_path,
                weights_only=True,
                monitor=self.monitor,
                value=self.best,
                **self.extra,
            )
            if trainer.fabric.is_global_zero:
                write_best(
                    self.best_path.with_suffix(".json"),
                    self.monitor,
                    trainer.epoch,
                    trainer.step,
                    metrics,
                )

    def on_epoch_end(self, trainer) -> None:
        # After every on_validation_end, so other callbacks' state is current too.
        trainer.save(self.dirpath / "last.ckpt", **self.extra)

    def on_fit_end(self, trainer) -> None:
        if self.best is None:
            logger.warning(f"{self.monitor} was never a validation metric; no best.ckpt written")
            return
        for lg in trainer.fabric.loggers:
            lg.log_metrics(
                {f"best/{self.monitor}": self.best, "best/epoch": self.best_epoch},
                step=trainer.step,
            )
            lg.log_hyperparams({"best_checkpoint": str(self.best_path)})
            if self.log_artifact and hasattr(lg, "log_artifact"):
                lg.log_artifact(self.best_path)

    def state_dict(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch}

    def load_state_dict(self, state: dict) -> None:
        self.best, self.best_epoch = state["best"], state["best_epoch"]


class EarlyStopping:
    """Stop when ``monitor`` has not improved for ``patience`` validations."""

    def __init__(self, monitor: str = "val/miou", mode: str = "max", patience: int = 10) -> None:
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.best: float | None = None
        self.bad = 0

    def on_validation_end(self, trainer, metrics: dict[str, float]) -> None:
        if self.monitor not in metrics:
            return
        if _improved(metrics[self.monitor], self.best, self.mode):
            self.best, self.bad = metrics[self.monitor], 0
            return
        self.bad += 1
        trainer.should_stop = self.bad >= self.patience
        if trainer.should_stop:
            logger.info(
                f"early stopping at epoch {trainer.epoch}: {self.monitor} has not improved "
                f"for {self.bad} validations (best {self.best})"
            )

    def state_dict(self) -> dict:
        return {"best": self.best, "bad": self.bad}

    def load_state_dict(self, state: dict) -> None:
        self.best, self.bad = state["best"], state["bad"]


class OptunaPruning:
    """Report ``monitor`` to an Optuna trial after each validation and abort the
    run with ``optuna.TrialPruned`` when the study's pruner says so."""

    def __init__(self, trial: optuna.Trial, monitor: str = "val/miou") -> None:
        self.trial = trial
        self.monitor = monitor

    def on_validation_end(self, trainer, metrics: dict[str, float]) -> None:
        # shortcut: single-process trials only; with DDP every rank would report to the
        # trial, upgrade by reporting on rank 0 and broadcasting the decision.
        if self.monitor not in metrics:
            return
        self.trial.report(metrics[self.monitor], trainer.epoch)
        if self.trial.should_prune():
            for lg in trainer.fabric.loggers:
                lg.finalize("pruned")
            raise optuna.TrialPruned(f"pruned at epoch {trainer.epoch}")
