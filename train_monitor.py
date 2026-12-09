"""Train and save a healthy-only monitor for a saved PPO agent."""

from datetime import datetime
from pathlib import Path

import torch

from agent import load_agent, model_path
from monitor import Monitor
from predictor import PredictorMonitor

MODEL: Path | None = None
MONITOR: Monitor = PredictorMonitor()


def train(path: Path | None = MODEL, monitor: Monitor = MONITOR) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    monitor.train(load_agent(path))
    folder = path.parent / monitor.name / f"{datetime.now():%Y%m%d-%H%M%S-%f}"
    monitor.save(folder)
    print(f"Saved {folder}; threshold = {monitor.threshold:.4f}")
    return folder


if __name__ == "__main__":
    train()
