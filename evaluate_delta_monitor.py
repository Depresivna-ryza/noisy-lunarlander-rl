"""Evaluate the delta-history Mahalanobis monitor and plot alarms."""

from datetime import datetime
from pathlib import Path

import torch

from agent import load_agent, model_path
from delta_mahalanobis import DeltaMahalanobisMonitor
from evaluate_monitor import evaluate

MODEL: Path | None = None
MONITOR: Path | None = None


def evaluate_saved(path: Path | None = MODEL, monitor_path: Path | None = MONITOR) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    if monitor_path is None:
        monitor_path = max(
            path.parent.glob("delta-monitor-*/monitor.npz"),
            key=lambda candidate: candidate.stat().st_mtime,
        )
    monitor = DeltaMahalanobisMonitor.load(monitor_path)
    folder = monitor_path.parent / f"evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}"
    return evaluate(monitor, load_agent(path), folder)


if __name__ == "__main__":
    evaluate_saved()
