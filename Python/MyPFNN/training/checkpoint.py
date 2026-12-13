"""Checkpoint persistence, isolated from the training loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .config import TrainConfig


@dataclass
class CheckpointState:
    macro_epoch: int
    chunk: int
    stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    rng_state: Any


class CheckpointStore:
    """Writes the original key layout so older checkpoints remain loadable."""

    def __init__(self, out_dir: Path):
        self.directory = Path(out_dir) / "checkpoints"
        self.last_path = self.directory / "last.pt"

    def save(self, path: Path, model: torch.nn.Module,
             optimizer: torch.optim.Optimizer, macro_epoch: int, chunk: int,
             rng: np.random.RandomState, config: TrainConfig,
             stats: Sequence[np.ndarray]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "macro_epoch": macro_epoch,
            "chunk": chunk,
            "rng_state": rng.get_state(),
            "dropout_generators": [
                g.get_state() for g in getattr(model, "_dropout_generators", [])
                if g is not None],
            "data": str(config.data),
            "seed": config.seed,
            "alpha": config.alpha,
            "macro_epochs": config.macro_epochs,
            "chunks": config.chunks,
            "batchsize": config.batchsize,
            "Xmean": stats[0], "Xstd": stats[1],
            "Ymean": stats[2], "Ystd": stats[3],
        }, str(path))
        return path

    def save_last(self, model, optimizer, macro_epoch: int, chunk: int,
                  rng, config: TrainConfig, stats) -> Path:
        return self.save(self.last_path, model, optimizer, macro_epoch, chunk,
                         rng, config, stats)

    def save_epoch(self, macro_epoch: int, model, optimizer, chunk: int,
                   rng, config: TrainConfig, stats) -> Path:
        path = self.directory / ("macro_%03d.pt" % macro_epoch)
        return self.save(path, model, optimizer, macro_epoch, chunk,
                         rng, config, stats)

    def load_last(self, model: torch.nn.Module,
                  optimizer: torch.optim.Optimizer,
                  device: torch.device) -> CheckpointState:
        if not self.last_path.exists():
            raise SystemExit("--resume given but %s does not exist"
                             % self.last_path)
        checkpoint = torch.load(str(self.last_path), map_location=device,
                                weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generators = getattr(model, "_dropout_generators", [])
        for generator, state in zip(
                generators, checkpoint.get("dropout_generators", [])):
            generator.set_state(state.cpu())
        stats = tuple(checkpoint[key]
                      for key in ("Xmean", "Xstd", "Ymean", "Ystd"))
        return CheckpointState(
            macro_epoch=int(checkpoint["macro_epoch"]),
            chunk=int(checkpoint["chunk"]),
            stats=stats,
            rng_state=checkpoint["rng_state"],
        )

    def load_raw(self, device: torch.device) -> dict[str, Any]:
        return torch.load(str(self.last_path), map_location=device,
                          weights_only=False)
