"""Train and save a healthy-only monitor for a saved PPO agent."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

import torch

import mahalanobis
from agent import load_agent, model_path
from mahalanobis import MahalanobisMonitor
from predictor import PredictorConfig, PredictorMonitor
from vae import VAEConfig, VAEMonitor

MODEL: Path | None = None
MONITOR_TYPE: Literal["mahalanobis", "vae", "predictor"] = "predictor"
VAE_CONFIG = VAEConfig()
PREDICTOR_CONFIG = PredictorConfig()


def train(
    path: Path | None = MODEL, kind: Literal["mahalanobis", "vae", "predictor"] = MONITOR_TYPE
) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    agent = load_agent(path)
    if kind == "predictor":
        monitor = PredictorMonitor(PREDICTOR_CONFIG)
    elif kind == "vae":
        monitor = VAEMonitor(VAE_CONFIG)
    else:
        monitor = MahalanobisMonitor()
    monitor.train(agent)
    folder = path.parent / f"monitor-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    output = folder / ("monitor.npz" if kind == "mahalanobis" else "monitor.pt")
    monitor.save(output)
    if isinstance(monitor, PredictorMonitor):
        parameters = asdict(monitor.config)
        score = "Causal rolling mean of healthy-error-normalized next-observation MSE"
    elif isinstance(monitor, VAEMonitor):
        parameters = asdict(monitor.config)
        score = "Newest observation standardized reconstruction MSE (posterior mean)"
    else:
        parameters = {
            "train_episodes": mahalanobis.TRAIN_EPISODES,
            "calibration_episodes": mahalanobis.CALIBRATION_EPISODES,
            "train_seed": mahalanobis.TRAIN_SEED,
            "calibration_seed": mahalanobis.CALIBRATION_SEED,
            "threshold_quantile": mahalanobis.THRESHOLD_QUANTILE,
            "covariance_regularization": mahalanobis.COVARIANCE_REGULARIZATION,
        }
        score = "Mahalanobis distance (square root of quadratic form)"
    settings = {
        "monitor": type(monitor).__name__,
        "agent": str(path.resolve()),
        "features": "observation[:]" if kind == "predictor" else "observation[:6]",
        "calibration_unit": "healthy_episode_maximum",
        **parameters,
        "score": score,
        "threshold": monitor.threshold,
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved {output}; threshold = {monitor.threshold:.4f}")
    return output


if __name__ == "__main__":
    train()
