"""Evaluate the layer-activation Mahalanobis monitor and plot alarms.

The monitor's .npz holds the Gaussian but not the network, so this script attaches
the agent it also uses to drive the environment before handing the monitor to the
shared evaluator.
"""

from datetime import datetime
from pathlib import Path

import torch

from agent import load_agent, model_path
from evaluate_monitor import evaluate
from layer_mahalanobis import LayerMahalanobisMonitor

MODEL: Path | None = None
MONITOR: Path | None = None


def evaluate_saved(path: Path | None = MODEL, monitor_path: Path | None = MONITOR) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    if monitor_path is None:
        monitor_path = max(
            path.parent.glob("layer-monitor-*/monitor.npz"),
            key=lambda candidate: candidate.stat().st_mtime,
        )
    agent = load_agent(path)
    monitor = LayerMahalanobisMonitor.load(monitor_path)
    monitor.agent = agent
    folder = monitor_path.parent / f"evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}"
    return evaluate(monitor, agent, folder)


if __name__ == "__main__":
    evaluate_saved()
