"""Train and save a healthy-only monitor for a saved PPO agent."""

import json
from datetime import datetime
from pathlib import Path

import torch

import mahalanobis
from agent import load_agent, model_path
from mahalanobis import MahalanobisMonitor

MODEL: Path | None = None


def train(path: Path | None = MODEL) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    agent = load_agent(path)
    monitor = MahalanobisMonitor()
    monitor.train(agent)
    folder = path.parent / f"monitor-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    output = folder / "monitor.npz"
    monitor.save(output)
    settings = {
        "monitor": type(monitor).__name__,
        "agent": str(path.resolve()),
        "features": "observation[:6]",
        "train_episodes": mahalanobis.TRAIN_EPISODES,
        "calibration_episodes": mahalanobis.CALIBRATION_EPISODES,
        "train_seed": mahalanobis.TRAIN_SEED,
        "calibration_seed": mahalanobis.CALIBRATION_SEED,
        "threshold_quantile": mahalanobis.THRESHOLD_QUANTILE,
        "covariance_regularization": mahalanobis.COVARIANCE_REGULARIZATION,
        "score": "Mahalanobis distance (square root of quadratic form)",
        "threshold": monitor.threshold,
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved {output}; threshold = {monitor.threshold:.4f}")
    return output


if __name__ == "__main__":
    train()
