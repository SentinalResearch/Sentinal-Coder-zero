"""Thin experiment-tracking wrapper: W&B + a local CSV copy of every logged value.

All code logs through Tracker, never wandb directly, so the backend can be swapped later.
"""

from __future__ import annotations

import csv
import time
from typing import Any

from sentinal import paths


class Tracker:
    def __init__(
        self,
        name: str,
        config: dict[str, Any] | None = None,
        project: str = "sentinal-coder",
        mode: str = "online",
        group: str | None = None,
    ):
        self.dir = paths.run_dir(name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._csv = self.dir / "metrics.csv"
        self._fields: list[str] | None = None
        self._run = None
        if mode != "disabled":
            import wandb

            self._run = wandb.init(
                project=project,
                name=name,
                group=group,
                config=config or {},
                mode=mode,
                dir=str(paths.WANDB_DIR),
            )

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        row = {"time": round(time.time(), 1), "step": step, **metrics}
        if self._run is not None:
            self._run.log(metrics, step=step)
        new_file = not self._csv.exists()
        if self._fields is None:
            self._fields = list(row)
        with self._csv.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._fields, extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerow(row)

    def summary(self, values: dict[str, Any]) -> None:
        if self._run is not None:
            self._run.summary.update(values)

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
