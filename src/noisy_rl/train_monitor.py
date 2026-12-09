"""Train and save a healthy-only monitor for a saved PPO agent."""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import torch

from noisy_rl.agent import load_agent, model_path
from noisy_rl.monitor import Monitor, monitor_types
from noisy_rl.monitors.predictor import PredictorMonitor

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


def main() -> None:
    monitors = monitor_types()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("monitor", nargs="?", choices=monitors, help="Monitor type to train")
    args = parser.parse_args()
    train(monitor=MONITOR if args.monitor is None else monitors[args.monitor]())


if __name__ == "__main__":
    main()
