"""Train and save a healthy-only layer-activation monitor for a saved PPO agent."""

import json
from datetime import datetime
from pathlib import Path

import torch

import layer_mahalanobis
from agent import load_agent, model_path
from layer_mahalanobis import LayerMahalanobisMonitor

MODEL: Path | None = None


def train(path: Path | None = MODEL, site: str = layer_mahalanobis.SITE) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    agent = load_agent(path)
    monitor = LayerMahalanobisMonitor(site)
    monitor.train(agent)
    folder = path.parent / f"layer-monitor-{monitor.site}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    output = folder / "monitor.npz"
    monitor.save(output)
    settings = {
        "monitor": type(monitor).__name__,
        "agent": str(path.resolve()),
        "site": monitor.site,
        "features": layer_mahalanobis.SITE_DESCRIPTIONS[monitor.site],
        "train_episodes": layer_mahalanobis.TRAIN_EPISODES,
        "calibration_episodes": layer_mahalanobis.CALIBRATION_EPISODES,
        "train_seed": layer_mahalanobis.TRAIN_SEED,
        "calibration_seed": layer_mahalanobis.CALIBRATION_SEED,
        "threshold_quantile": layer_mahalanobis.THRESHOLD_QUANTILE,
        "covariance_regularization": layer_mahalanobis.COVARIANCE_REGULARIZATION,
        "score": "Mahalanobis distance (square root of quadratic form)",
        "threshold": monitor.threshold,
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved {output}; site = {monitor.site}; threshold = {monitor.threshold:.4f}")
    return output


if __name__ == "__main__":
    train()
