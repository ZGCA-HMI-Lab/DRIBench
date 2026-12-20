"""Opt-in, bounded stage timing; never changes losses or performs collectives."""
import csv
import logging
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


class StepProfile:
    fields = ("step", "data_wait", "prepare", "forward", "backward_and_step", "optimizer_wrappers", "metrics", "total")

    def __init__(self, limit, rank, output_dir):
        self.limit = int(limit)
        self.rank = rank
        self.path = Path(output_dir) / f"step_profile_rank{rank}.csv" if self.limit > 0 else None
        self.active = False
        self.samples = 0
        self.previous = time.monotonic()

    def start(self, step):
        self.active = self.samples < self.limit
        self.samples += 1
        if self.active:
            self.row = dict.fromkeys(self.fields, 0.0)
            self.row["step"] = step + 1
            self.mark("data_wait")

    def mark(self, stage):
        if not self.active:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.monotonic()
        self.row[stage] = now - self.previous
        self.previous = now

    def finish(self):
        if not self.active:
            return
        self.row["total"] = sum(self.row[key] for key in self.fields[1:-1])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with self.path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fields)
            if new:
                writer.writeheader()
            writer.writerow(self.row)
        if self.rank == 0:
            logger.info("[step-profile rank=0] %s", " ".join(
                f"{key}={value:.3f}" for key, value in self.row.items()))

    def after_step(self):
        # Exclude logging/checkpoint writes from the next data-wait measurement.
        if self.active:
            self.previous = time.monotonic()
