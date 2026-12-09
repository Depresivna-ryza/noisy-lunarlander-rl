"""Saved monitor directories carry their type and hide checkpoint formats."""

import json
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from noisy_rl import evaluate_monitor
from noisy_rl.agent import Agent
from noisy_rl.monitor import Monitor, latest_monitor
from noisy_rl.monitors import layer_mahalanobis
from noisy_rl.monitors.delta_mahalanobis import DeltaMahalanobisMonitor
from noisy_rl.monitors.history_mahalanobis import HistoryMahalanobisMonitor
from noisy_rl.monitors.layer_mahalanobis import LayerMahalanobisMonitor
from noisy_rl.monitors.mahalanobis import MahalanobisMonitor
from noisy_rl.monitors.predictor import PredictorConfig, PredictorMonitor
from noisy_rl.monitors.vae import VAEConfig, VAEMonitor


@pytest.mark.parametrize(
    "monitor_class",
    [
        MahalanobisMonitor,
        HistoryMahalanobisMonitor,
        DeltaMahalanobisMonitor,
        LayerMahalanobisMonitor,
    ],
)
def test_gaussian_monitor_round_trip_restores_type_and_predictions(
    tmp_path: Path,
    monitor_class: type[MahalanobisMonitor]
    | type[HistoryMahalanobisMonitor]
    | type[DeltaMahalanobisMonitor]
    | type[LayerMahalanobisMonitor],
) -> None:
    monitor = monitor_class()
    dimensions = 6
    if isinstance(monitor, HistoryMahalanobisMonitor | DeltaMahalanobisMonitor):
        monitor.window = 3
        dimensions *= monitor.window
    elif isinstance(monitor, LayerMahalanobisMonitor):
        monitor.site = "logits"
        dimensions = 3
    monitor.mean = np.zeros(dimensions)
    monitor.scale = np.ones(dimensions)
    monitor.precision = np.eye(dimensions)
    monitor.threshold = 5.0
    agent = cast(Agent, Mock())
    if isinstance(monitor, LayerMahalanobisMonitor):
        monitor.agent = agent

    folder = tmp_path / monitor.name / "001"
    monitor.save(folder)
    loaded = Monitor.load(folder, agent)
    assert type(loaded) is monitor_class
    assert loaded.threshold == monitor.threshold
    settings = json.loads((folder / "settings.json").read_text())
    assert settings["monitor"] == monitor.name
    assert settings["threshold"] == monitor.threshold
    if isinstance(loaded, LayerMahalanobisMonitor):
        assert loaded.agent is agent
        assert settings["calibration_unit"] == "healthy_observation"
        assert loaded.site == "logits"
    elif isinstance(loaded, HistoryMahalanobisMonitor | DeltaMahalanobisMonitor):
        assert loaded.window == 3
        assert settings["window"] == 3
        assert settings["calibration_unit"] == "healthy_episode_maximum"
    else:
        assert settings["calibration_unit"] == "healthy_episode_maximum"

    # Layer features normally come from the PPO network; no training is needed here.
    with patch.object(layer_mahalanobis, "site_tensor", return_value=torch.ones(1, 3)):
        observation = np.arange(8, dtype=np.float32)
        assert loaded.reset(observation) == monitor.reset(observation)
        for step in range(20):
            observation = np.full(8, step, dtype=np.float32)
            assert loaded.step(0, observation) == monitor.step(0, observation)


@pytest.mark.parametrize("kind", ["mahalanobis", "predictor", "vae"])
@pytest.mark.parametrize("explicit", [False, True])
def test_evaluation_loads_latest_or_explicit_monitor_folder(
    tmp_path: Path, kind: str, explicit: bool
) -> None:
    monitor: Monitor
    if kind == "predictor":
        neural = PredictorMonitor(PredictorConfig(hidden_size=4))
        neural.mean = torch.zeros(8)
        neural.scale = torch.ones(8)
        monitor = neural
    elif kind == "vae":
        vae = VAEMonitor(VAEConfig(hidden_size=4, latent_size=2))
        vae.mean = torch.zeros(6)
        vae.scale = torch.ones(6)
        monitor = vae
    else:
        gaussian = MahalanobisMonitor()
        gaussian.mean = np.zeros(6)
        gaussian.scale = np.ones(6)
        gaussian.precision = np.eye(6)
        monitor = gaussian
    monitor.threshold = 1.0
    older = tmp_path / monitor.name / "001"
    newer = tmp_path / monitor.name / "002"
    monitor.save(older)
    monitor.save(newer)
    expected = older if explicit else newer
    with (
        patch.object(evaluate_monitor, "load_agent") as load_agent,
        patch.object(evaluate_monitor, "evaluate") as evaluate,
    ):
        result = evaluate_monitor.evaluate_saved(
            tmp_path / "agent.zip", older if explicit else None
        )
    assert result is evaluate.return_value
    assert type(evaluate.call_args.args[0]) is type(monitor)
    assert evaluate.call_args.args[1] is load_agent.return_value
    assert evaluate.call_args.args[2].parent == expected


def test_latest_monitor_compares_timestamps_across_types_and_ignores_evaluations(
    tmp_path: Path,
) -> None:
    for name, timestamp in (("vae", "001"), ("mahalanobis", "003"), ("predictor", "002")):
        folder = tmp_path / name / timestamp
        folder.mkdir(parents=True)
        (folder / "settings.json").write_text(json.dumps({"monitor": name}))
    evaluation = tmp_path / "vae" / "001" / "evaluation-999"
    evaluation.mkdir()
    (evaluation / "settings.json").write_text("{}")
    (tmp_path / "predictor" / "004").mkdir()  # An incomplete save is not selectable.
    assert latest_monitor(tmp_path) == tmp_path / "mahalanobis" / "003"
    assert latest_monitor(tmp_path, PredictorMonitor.name) == tmp_path / "predictor" / "002"


def test_latest_monitor_reports_missing_runs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No saved monitor"):
        latest_monitor(tmp_path)


def test_shared_loader_reports_unknown_monitor_name(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_text('{"monitor": "unknown"}')
    with pytest.raises(ValueError, match="Unknown monitor name"):
        Monitor.load(tmp_path)
