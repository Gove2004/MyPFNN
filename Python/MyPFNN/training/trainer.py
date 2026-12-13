"""The PFNN training loop, extracted from the original procedural script.

The numeric behaviour is unchanged: same normalisation masking, same
four-expert model, same shuffle/batch order, same Adam settings and the same
checkpoint schedule.  Only the code structure is different.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch

from .. import data as data_mod
from .. import export
from ..model import build_network
from .checkpoint import CheckpointStore
from .config import TrainConfig
from .logging_utils import resolve_device
from .metrics import BatchMetrics, ChunkMetrics, LossTrend


class Trainer:
    """Owns model/optimizer lifecycle, the epoch loop and final artefacts."""

    def __init__(self, config: TrainConfig, logger: logging.Logger,
                 log_file: Path | None = None):
        self.config = config
        self.logger = logger
        self.log_file = Path(log_file) if log_file else config.log_file
        self.device = resolve_device(config.device)
        self.model: torch.nn.Module | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.rng: np.random.RandomState | None = None
        self.stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.checkpoints = CheckpointStore(config.out_dir)
        self.X = None
        self.Y = None
        self.P = None
        self._start_time = 0.0
        self._trend = LossTrend()

    def run(self) -> int:
        config = self.config
        config.validate()
        self.logger.info("device: %s", self.device)

        self._load_database()
        self._prepare_normalisation()
        self._build_model()
        start_macro = self._restore_if_requested()

        self._start_time = time.time()
        for macro_epoch in range(start_macro, config.macro_epochs):
            rng = self.rng
            rng.shuffle(self._index)
            chunk_losses = []

            for chunk in range(config.chunks):
                chunk_loss = self._train_chunk(macro_epoch, chunk)
                chunk_losses.append(chunk_loss)

                if config.save_every_chunk:
                    export.save_network_npz(
                        self.model, config.out_dir / "network.npz")

            mean_loss = float(np.mean(chunk_losses))
            previous = (self._trend.means[-1]
                        if self._trend.means else mean_loss)
            self.logger.info(
                "[MacroEpoch] %03d mean %.6f diff %+.6f",
                macro_epoch + 1, mean_loss, mean_loss - previous)
            self._trend.add(mean_loss)

            if (config.checkpoint_every
                    and (macro_epoch + 1) % config.checkpoint_every == 0):
                self.checkpoints.save_epoch(
                    macro_epoch + 1, self.model, self.optimizer,
                    config.chunks, self.rng, config, self.stats)

        self._export_final()
        return 0

    # ------------------------------------------------------------------ data
    def _load_database(self) -> None:
        config = self.config
        self.X, self.Y, self.P = data_mod.load_database(config.data)
        self.logger.info("database: %s  X%s Y%s P%s",
                         config.data, self.X.shape, self.Y.shape, self.P.shape)
        if not (len(self.X) == len(self.Y) == len(self.P)):
            raise SystemExit("X/Y/P length mismatch")
        self._index = np.arange(len(self.X))

    def _prepare_normalisation(self) -> None:
        config = self.config
        self.stats = data_mod.compute_normalisation(self.X, self.Y)
        config.out_dir.mkdir(parents=True, exist_ok=True)
        data_mod.save_norm_bins(config.out_dir, *self.stats)
        data_mod.save_norm_npz(config.out_dir / "norm.npz", *self.stats)

        bad = data_mod.check_finite_chunked(("X", self.X), ("Y", self.Y))
        if bad:
            raise SystemExit(
                "%s contains NaN/Inf. The database may be degenerate "
                "(e.g. too few clips / no terrain variation). Use more clips."
                % bad)
        self.logger.info(
            "raw database finite (block check); normalising per chunk")

    # ----------------------------------------------------------------- model
    def _build_model(self) -> None:
        config = self.config
        self.model, self.rng, trainer_seed = build_network(
            config.seed, self.device)
        parameter_count = sum(p.numel() for p in self.model.parameters())
        self.logger.info("network: %d parameters (trainer_seed=%d)",
                         parameter_count, trainer_seed)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.alpha,
            betas=(0.9, 0.999), eps=1e-8)

    def _restore_if_requested(self) -> int:
        if not self.config.resume:
            return 0
        state = self.checkpoints.load_last(
            self.model, self.optimizer, self.device)
        self.rng.set_state(state.rng_state)
        if not all(np.array_equal(a, b) for a, b in zip(state.stats, self.stats)):
            self.logger.info(
                "WARNING: normalisation stats differ from checkpoint")
        self.logger.info("resumed %s at macro %d/%d",
                         self.checkpoints.last_path, state.macro_epoch,
                         self.config.macro_epochs)
        return state.macro_epoch

    # ------------------------------------------------------------- training
    def _train_chunk(self, macro_epoch: int, chunk: int) -> float:
        config = self.config
        start = (chunk * len(self._index)) // config.chunks
        stop = ((chunk + 1) * len(self._index)) // config.chunks
        indices = self._index[start:stop]
        batch_count = len(indices) // config.batchsize
        if batch_count == 0:
            raise SystemExit(
                "chunk %d has %d samples < batchsize %d"
                % (chunk, len(indices), config.batchsize))

        # Whole chunk → device once; normalise the copy in place so memmapped
        # X/Y are never duplicated in RAM.
        x_chunk_np = self.X[indices]
        x_chunk_np -= self.stats[0]
        x_chunk_np /= self.stats[1]
        y_chunk_np = self.Y[indices]
        y_chunk_np -= self.stats[2]
        y_chunk_np /= self.stats[3]

        x_chunk = torch.from_numpy(x_chunk_np).to(self.device)
        p_chunk = torch.from_numpy(self.P[indices]).to(self.device).unsqueeze(1)
        y_chunk = torch.from_numpy(y_chunk_np).to(self.device)
        x_chunk = torch.cat([x_chunk, p_chunk], dim=1)  # 343 = 342 + phase

        self.model.train()
        metrics = ChunkMetrics()
        for batch in range(batch_count):
            xb = x_chunk[batch * config.batchsize:
                         (batch + 1) * config.batchsize]
            yb = y_chunk[batch * config.batchsize:
                         (batch + 1) * config.batchsize]

            self.optimizer.zero_grad(set_to_none=True)
            output = self.model(xb)
            mse = torch.mean((output - yb) ** 2)
            loss = mse + self.model.weight_cost()
            if not torch.isfinite(loss):
                self.checkpoints.save_last(
                    self.model, self.optimizer, macro_epoch, chunk,
                    self.rng, config, self.stats)
                raise RuntimeError(
                    "non-finite loss at macro %d chunk %d batch %d "
                    "(checkpoint saved to %s)"
                    % (macro_epoch, chunk, batch,
                       self.checkpoints.last_path))
            loss.backward()
            self.optimizer.step()

            metrics.add(BatchMetrics(
                loss=float(loss.detach().cpu()),
                mse=float(mse.detach().cpu()),
                reg=float(self.model.weight_cost().detach().cpu()),
            ))

        self.logger.info(
            "[macro %02d/%02d chunk %02d/%02d] loss %.6f mse %.6f reg %.6f "
            "batches %d (%.1fs)",
            macro_epoch + 1, config.macro_epochs, chunk + 1, config.chunks,
            metrics.loss, metrics.mse, metrics.reg, metrics.count,
            time.time() - self._start_time)
        return metrics.loss

    # --------------------------------------------------------------- output
    def _export_final(self) -> None:
        config = self.config
        export.save_network_npz(self.model, config.out_dir / "network.npz")
        self.checkpoints.save_last(
            self.model, self.optimizer, config.macro_epochs, config.chunks,
            self.rng, config, self.stats)
        data_mod.save_norm_bins(config.out_dir, *self.stats)
        data_mod.save_norm_npz(config.out_dir / "norm.npz", *self.stats)

        if config.phase_bins:
            export.save_phase_bins(self.model, config.out_dir / "phase_bins")
            self.logger.info("phase bins: %s", config.out_dir / "phase_bins")

        trend = self._trend.summary()
        if trend:
            self.logger.info("loss trend: %s", trend)
        self.logger.info(
            "done in %.1fs; network=%s; log=%s",
            time.time() - self._start_time,
            config.out_dir / "network.npz", self.log_file)
