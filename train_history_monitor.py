"""Train and save a healthy-only observation-history monitor for a saved PPO agent."""

import json
from datetime import datetime
from pathlib import Path

import torch

import history_mahalanobis
from agent import load_agent, model_path
from history_mahalanobis import HistoryMahalanobisMonitor

MODEL: Path | None = None


def train(
    path: Path | None = MODEL,
    window: int = history_mahalanobis.WINDOW,
) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    agent = load_agent(path)
    monitor = HistoryMahalanobisMonitor(window)
    monitor.train(agent)
    folder = path.parent / f"history-monitor-w{monitor.window}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    output = folder / "monitor.npz"
    monitor.save(output)
    settings = {
        "monitor": type(monitor).__name__,
        "agent": str(path.resolve()),
        "features": f"observation[:6], {monitor.window} consecutive observations",
        "window": monitor.window,
        "calibration_unit": "healthy_episode_maximum",
        "train_episodes": history_mahalanobis.TRAIN_EPISODES,
        "calibration_episodes": history_mahalanobis.CALIBRATION_EPISODES,
        "train_seed": history_mahalanobis.TRAIN_SEED,
        "calibration_seed": history_mahalanobis.CALIBRATION_SEED,
        "threshold_quantile": history_mahalanobis.THRESHOLD_QUANTILE,
        "covariance_regularization": history_mahalanobis.COVARIANCE_REGULARIZATION,
        "score": "Mahalanobis distance (square root of quadratic form)",
        "threshold": monitor.threshold,
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved {output}; window = {monitor.window}; threshold = {monitor.threshold:.4f}")
    return output


if __name__ == "__main__":
    train()
