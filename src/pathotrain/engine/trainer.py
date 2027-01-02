"""Task-agnostic training loop on Lightning Fabric.

Fabric handles devices, the distributed strategy (``"ddp"``, ``"fsdp"``, ...),
mixed precision and checkpoint I/O; this module owns the loop. For several
GPUs, launch the script with ``fabric run`` or ``torchrun``, or set
``devices`` and let :meth:`Trainer.fit` spawn the processes.
"""

import time
import warnings
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from lightning_fabric import Fabric
from lightning_fabric.loggers import Logger
from loguru import logger
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.data import DataLoader
from torch.utils.flop_counter import flop_registry

from pathotrain.engine.task import Task


@dataclass
class TrainerConfig:
    """Loop and Fabric settings, logged as hyperparameters with every run."""

    max_epochs: int = 10
    accelerator: str = "auto"
    strategy: str = "auto"
    devices: int | str = "auto"
    num_nodes: int = 1
    precision: str = "bf16-mixed"
    accumulate: int = 1  # batches per optimizer step
    grad_clip: float | None = None  # max gradient norm
    # "epoch": one row per epoch with the mean train loss, the learning rate and the
    # validation metrics. "step": train loss and learning rate every `log_every`
    # optimizer steps, plus the validation metrics per epoch.
    log_interval: Literal["epoch", "step"] = "epoch"
    log_every: int = 50
    # Validate after every `val_every` epochs and after the last one (e.g. when it is slow).
    val_every: int = 1
    # The GPU's dense peak TFLOP/s at the training precision (its spec sheet), for system/mfu.
    peak_tflops: float | None = None

    def __post_init__(self) -> None:
        if self.log_interval not in ("epoch", "step"):
            raise ValueError(f"log_interval must be 'epoch' or 'step', got {self.log_interval!r}")
        if self.val_every < 1:
            raise ValueError(f"val_every must be >= 1, got {self.val_every}")


class Trainer:
    """Train any :class:`Task`.

    Callbacks are objects with any of the hooks ``on_validation_end(trainer,
    metrics)``, ``on_epoch_end(trainer)`` (after all ``on_validation_end``) and
    ``on_fit_end(trainer)``; they run on every rank. Callbacks with
    ``state_dict`` / ``load_state_dict`` are saved in full checkpoints and
    restored on resume. Loggers are Fabric loggers (e.g. :class:`MLflowLogger`,
    :class:`CSVLogger`) and log from rank 0 only. Set ``trainer.should_stop =
    True`` from a callback to end training after the current epoch.
    """

    def __init__(
        self,
        config: TrainerConfig | None = None,
        callbacks: list | None = None,
        loggers: list[Logger] | None = None,
    ) -> None:
        self.config = config or TrainerConfig()
        self.callbacks = list(callbacks or [])
        c = self.config
        self.fabric = Fabric(
            accelerator=c.accelerator,
            strategy=c.strategy,
            devices=c.devices,
            num_nodes=c.num_nodes,
            precision=c.precision,
            callbacks=self.callbacks,
            loggers=loggers,
        )
        self.task: Task | None = None
        self.optimizer = None
        self.scheduler = None
        self.epoch = 0
        self.step = 0
        self.should_stop = False
        self.step_flops: int | None = None  # of one optimizer step, counted on the first
        self.throughput: dict[str, float] = {}

    def fit(
        self,
        task: Task,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        hparams: dict | None = None,
        ckpt_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Train for ``max_epochs`` (or until a callback stops it), validating
        after each epoch, and return the last validation metrics.

        Args:
            hparams: Extra hyperparameters to log next to the trainer config.
            ckpt_path: Resume model, optimizer, counters and callback state from a
                full checkpoint written by :meth:`save` (e.g. ``last.ckpt``). The
                scheduler is rebuilt for this run's length and replayed to the saved
                step, so ``max_epochs`` may change; it must depend on the step only.
        """
        fabric, c = self.fabric, self.config
        fabric.launch()
        # shortcut: moves the whole task to the device before sharding, upgrade for FSDP
        # models that do not fit on one GPU.
        task.to(fabric.device)
        train_loader = fabric.setup_dataloaders(train_loader)
        if val_loader is not None:
            val_loader = fabric.setup_dataloaders(val_loader)
        steps_per_epoch = -(-len(train_loader) // c.accumulate)
        optimizer, self.scheduler = task.configure_optimizers(
            steps_per_epoch * c.max_epochs, steps_per_epoch
        )
        task.model, self.optimizer = fabric.setup(task.model, optimizer)
        self.task = task
        if ckpt_path is not None:
            self.load(ckpt_path)
        for lg in fabric.loggers:
            lg.log_hyperparams({**asdict(c), **(hparams or {})})

        metrics: dict[str, float] = {}
        status = "failed"
        try:
            while self.epoch < c.max_epochs and not self.should_stop:
                train = self._train_epoch(train_loader)
                self.epoch += 1
                due = self.epoch % c.val_every == 0 or self.epoch == c.max_epochs
                metrics = self.validate(val_loader) if val_loader is not None and due else {}
                logs = {**train, **metrics} if c.log_interval == "epoch" else metrics
                logs = {**logs, **self.throughput, **peak_gpu_memory(fabric.device)}
                if logs:
                    fabric.log_dict({"epoch": self.epoch, **logs}, step=self.step)
                logger.info(f"epoch {self.epoch}/{c.max_epochs} {_fmt({**train, **metrics})}")
                if metrics:
                    fabric.call("on_validation_end", trainer=self, metrics=metrics)
                fabric.call("on_epoch_end", trainer=self)
            fabric.call("on_fit_end", trainer=self)
            status = "success"
        finally:
            for lg in fabric.loggers:
                lg.finalize(status)
        return metrics

    def _train_epoch(self, loader: DataLoader) -> dict[str, float]:
        """Train one epoch; return the train logs averaged over its steps and ranks."""
        fabric, c, task = self.fabric, self.config, self.task
        task.train()
        totals: dict[str, torch.Tensor] = {}
        steps = 0
        start = time.perf_counter()
        for i, batch in enumerate(loader):
            last = (i + 1) % c.accumulate == 0 or i + 1 == len(loader)
            # The run's first micro-batch is counted (forward and backward, as run).
            count = self.step_flops is None
            # Skip the gradient all-reduce on accumulation steps.
            with (
                fabric.no_backward_sync(task.model, enabled=not last),
                FlopCounter() if count else nullcontext() as flops,
            ):
                loss, logs = task.training_step(batch)
                fabric.backward(loss / c.accumulate)
            if count:
                self.step_flops = flops.get_total_flops() * c.accumulate
            if not last:
                continue
            task.on_before_optimizer_step()
            if c.grad_clip is not None:
                fabric.clip_gradients(task.model, self.optimizer, max_norm=c.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad()
            task.on_optimizer_step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.step += 1
            steps += 1
            for k, v in logs.items():
                totals[k] = totals.get(k, 0) + v.detach()
            if c.log_interval == "step" and self.step % c.log_every == 0:
                logs = {f"train/{k}": v.item() for k, v in logs.items()}
                logs |= self._lrs()
                fabric.log_dict({"epoch": self.epoch, **logs}, step=self.step)
                logger.debug(f"step {self.step} {_fmt(logs)}")
        if fabric.device.type == "cuda":
            torch.cuda.synchronize(fabric.device)
        seconds = time.perf_counter() - start
        self.throughput = throughput(self.step_flops, steps, seconds, c.peak_tflops)
        means = fabric.all_reduce({k: v / steps for k, v in totals.items()}, reduce_op="mean")
        out = {f"train/{k}": v.item() for k, v in means.items()}
        return {**out, **self._lrs()}

    def _lrs(self) -> dict[str, float]:
        """``train/lr`` (the first parameter group's) and ``lr/<name>`` of each group the
        task gave a ``name``."""
        groups = self.optimizer.param_groups
        named = {f"lr/{g['name']}": g["lr"] for g in groups if "name" in g}
        return {"train/lr": groups[0]["lr"], **named}

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict[str, float]:
        """Run the task's validation over ``loader`` and return its metrics."""
        # shortcut: DistributedSampler pads the last batch by repeating samples, so DDP
        # metrics count a few tiles twice; fine for model selection, not for reporting.
        self.task.eval()
        for batch in loader:
            self.task.validation_step(batch)
        return self.task.compute_metrics()

    def evaluate(self, task: Task, loader: DataLoader) -> dict[str, float]:
        """Score ``task`` over ``loader`` with the trainer's device and precision,
        without training; use one device for metrics you report (see :meth:`validate`)."""
        self.fabric.launch()
        task.to(self.fabric.device)
        task.model = self.fabric.setup(task.model)
        self.task = task
        return self.validate(self.fabric.setup_dataloaders(loader))

    def save(self, path: str | Path, weights_only: bool = False, **extra) -> None:
        """Checkpoint ``model`` (a plain state dict), the task's ``checkpoint_state``,
        ``epoch``, ``step`` and ``extra``; unless ``weights_only``, also the optimizer,
        scheduler and callback state needed to resume. Call on every rank."""
        model = self.task.model
        state = {
            "model": trainable_state(model) if self.task.checkpoint_trainable_only else model,
            **self.task.checkpoint_state(),
            "epoch": self.epoch,
            "step": self.step,
            **extra,
        }
        if not weights_only:
            state["optimizer"] = self.optimizer
            state["callbacks"] = {
                key: cb.state_dict() for key, cb in self._stateful_callbacks().items()
            }
        self.fabric.save(path, state)

    def load(self, path: str | Path) -> None:
        # Fabric restores the model and optimizer in place and returns the other entries.
        partial = self.task.checkpoint_trainable_only
        modules = {
            **({} if partial else {"model": self.task.model}),
            **self.task.checkpoint_state(),
        }
        start_lrs = [g["lr"] for g in self.optimizer.param_groups]
        rest = self.fabric.load(path, {**modules, "optimizer": self.optimizer})
        if partial:
            load_trainable_state(self.task.model, rest["model"])
        if self.scheduler is not None:
            # A saved scheduler state would carry the old run length (cosine T_max), so a
            # longer resumed run would raise the lr again; replay the new schedule instead,
            # from its own start: the loaded lrs are already decayed, and it scales them.
            for group, lr in zip(self.scheduler.optimizer.param_groups, start_lrs, strict=True):
                group["lr"] = lr
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "Detected call of `lr_scheduler.step", UserWarning
                )
                for _ in range(rest["step"]):
                    self.scheduler.step()
        for key, cb in self._stateful_callbacks().items():
            if key in rest["callbacks"]:
                cb.load_state_dict(rest["callbacks"][key])
        self.epoch, self.step = rest["epoch"], rest["step"]

    def _stateful_callbacks(self) -> dict:
        # Keyed by position and class so two callbacks of one class stay apart.
        return {
            f"{i}:{type(cb).__name__}": cb
            for i, cb in enumerate(self.callbacks)
            if hasattr(cb, "state_dict")
        }


class FlopCounter(TorchDispatchMode):
    """The FLOPs of the operators run inside it, by PyTorch's per-operator
    formulas (``torch.utils.flop_counter``); the total of ``FlopCounterMode``
    without its per-module breakdown, whose module tracker kept a DPO step's
    activations alive under gradient checkpointing (11.5 GB -> out of memory at 32 GB)."""

    def __init__(self) -> None:
        super().__init__()
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        count = flop_registry.get(func._overloadpacket)
        if count is not None:
            self.total += count(*args, **kwargs, out_val=out)
        return out

    def get_total_flops(self) -> int:
        return self.total


def throughput(
    step_flops: float, steps: int, seconds: float, peak_tflops: float | None = None
) -> dict[str, float]:
    """``system/step_tflop`` (TFLOP per optimizer step), ``system/achieved_tflops``
    (over ``steps`` steps in ``seconds``, data loading included) and, with the GPU's
    ``peak_tflops``, ``system/mfu`` (their ratio), for one device."""
    achieved = step_flops * steps / seconds / 1e12
    out = {"system/step_tflop": step_flops / 1e12, "system/achieved_tflops": achieved}
    return out | ({"system/mfu": achieved / peak_tflops} if peak_tflops else {})


def peak_gpu_memory(device: torch.device) -> dict[str, float]:
    """PyTorch's peak GPU memory on ``device`` since the last call, in GB: what tensors
    held (``allocated``) and what its caching allocator held (``reserved``, the
    one that decides whether a batch fits); empty off CUDA."""
    if device.type != "cuda":
        return {}
    peak = {
        "system/gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        "system/gpu_peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
    }
    torch.cuda.reset_peak_memory_stats(device)
    return peak


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """``model``'s state dict without its frozen parameters: the trainable
    parameters and all buffers (which may change in training, e.g. norm statistics)."""
    return {
        k: v.detach()
        for k, v in model.state_dict(keep_vars=True).items()
        if not isinstance(v, nn.Parameter) or v.requires_grad
    }


def load_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load a :func:`trainable_state` into ``model`` (rebuilt with the same frozen
    weights), refusing a state that misses any of its trainable parameters or
    buffers or holds keys it lacks."""
    expected, saved = trainable_state(model).keys(), state.keys()
    missing, unexpected = sorted(expected - saved), sorted(saved - model.state_dict().keys())
    if missing or unexpected:
        raise KeyError(
            f"trainable state mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}"
        )
    model.load_state_dict(state, strict=False)


def _fmt(metrics: dict[str, float]) -> str:
    return " ".join(f"{k}={v:.4g}" for k, v in metrics.items())
