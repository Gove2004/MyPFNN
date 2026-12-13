"""Typed configuration for the PFNN training pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import paths


@dataclass(frozen=True)
class TrainConfig:
    """All knobs in one immutable object, independent of argparse names.

    Defaults mirror the original Theano trainer:
    Adam 1e-4, batch 32, 20 macro epochs x 10 chunks, seed 23456.
    """

    data: Path = paths.DEFAULT_DATABASE_PATH
    out_dir: Path = paths.DEFAULT_NETWORK_DIR
    log_dir: Path = paths.DEFAULT_LOG_DIR
    log_file: Path | None = None
    macro_epochs: int = 20
    chunks: int = 10
    batchsize: int = 32
    alpha: float = 1e-4
    seed: int = 23456
    device: str = "auto"
    checkpoint_every: int = 5
    save_every_chunk: bool = True
    phase_bins: bool = True
    resume: bool = False

    @classmethod
    def from_args(cls, args: Any) -> "TrainConfig":
        return cls(
            data=Path(args.data),
            out_dir=Path(args.out_dir),
            log_dir=Path(args.log_dir),
            log_file=Path(args.log_file) if args.log_file else None,
            macro_epochs=args.macro_epochs,
            chunks=args.chunks,
            batchsize=args.batchsize,
            alpha=args.alpha,
            seed=args.seed,
            device=args.device,
            checkpoint_every=args.checkpoint_every,
            save_every_chunk=not args.no_save_every_chunk,
            phase_bins=not args.no_phase_bins,
            resume=args.resume,
        )

    def validate(self) -> None:
        if self.macro_epochs < 0:
            raise SystemExit("macro-epochs must be >= 0")
        if self.chunks <= 0:
            raise SystemExit("chunks must be positive")
        if self.batchsize <= 0:
            raise SystemExit("batchsize must be positive")
        if self.checkpoint_every < 0:
            raise SystemExit("checkpoint-every must be >= 0")
        if self.alpha <= 0:
            raise SystemExit("alpha must be positive")
