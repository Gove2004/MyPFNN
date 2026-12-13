"""PyTorch PFNN trainer (CLI façade).

The numeric contract is unchanged from the original Theano script:
database keys, normalisation masking, four-expert model, ELU, inverted
dropout, Adam(1e-4), 20 macro epochs x 10 chunks, batch 32, the same
RandomState draw sequence, and the original ``network.npz`` keys.

The implementation now lives in :mod:`MyPFNN.training`:

* ``config.TrainConfig``      - immutable run configuration
* ``trainer.Trainer``         - data/model lifecycle and epoch loop
* ``checkpoint.CheckpointStore`` - resumable state
* ``metrics``                 - batch/chunk aggregates
* ``logging_utils``           - console/file logging and device choice

Usage (from Python):
    .venv/Scripts/python.exe -m MyPFNN.train_pfnn \
        --data Data/database/database.npz
    .venv/Scripts/python.exe -m MyPFNN.train_pfnn \
        --macro-epochs 2 --chunks 4   # quick check
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import paths
from .training.config import TrainConfig
from .training.logging_utils import (
    default_log_file,
    resolve_device,
    setup_logging,
)
from .training.trainer import Trainer

__all__ = [
    "parse_args",
    "main",
    "setup_logging",
    "resolve_device",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=paths.DEFAULT_DATABASE_PATH)
    p.add_argument("--out-dir", type=Path, default=paths.DEFAULT_NETWORK_DIR)
    p.add_argument("--log-dir", type=Path, default=paths.DEFAULT_LOG_DIR)
    p.add_argument("--log-file", type=Path, default=None)
    p.add_argument("--macro-epochs", type=int, default=20)
    p.add_argument("--chunks", type=int, default=10)
    p.add_argument("--batchsize", type=int, default=32)
    p.add_argument("--alpha", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=23456)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--checkpoint-every", type=int, default=5,
                   help="macro epochs between checkpoint.pt files (0 = final only)")
    p.add_argument("--no-save-every-chunk", action="store_true",
                   help="do not overwrite network.npz after every chunk")
    p.add_argument("--no-phase-bins", action="store_true",
                   help="skip the 50 x 6 raw float32 phase-bin export")
    p.add_argument("--resume", action="store_true",
                   help="continue from <out-dir>/checkpoints/last.pt")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    log_file = args.log_file or default_log_file(args.log_dir)
    logger, log_file = setup_logging(log_file)
    logger.info("log file: %s", log_file)
    logger.info("args: %s", vars(args))

    config = TrainConfig.from_args(args)
    trainer = Trainer(config, logger, log_file)
    return trainer.run()


if __name__ == "__main__":
    raise SystemExit(main())
