"""Causal prediction windows, healthy-only fitting, calibration, and persistence."""

import json
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

import evaluate_monitor
import predictor
import train_monitor
from agent import Agent
from monitor import Monitor, Prediction
from predictor import NextObservationPredictor, PredictorConfig, PredictorMonitor
from trajectories import Trajectory


def fitted_monitor(window_size: int = 3, score_window: int = 1) -> PredictorMonitor:
    monitor = PredictorMonitor(
        PredictorConfig(
            window_size=window_size, hidden_size=8, batch_size=4, score_window=score_window
        )
    )
    monitor.mean = torch.zeros(8)
    monitor.scale = torch.ones(8)
    monitor.threshold = 1.0
    with torch.no_grad():
        for parameter in monitor.model.parameters():
            parameter.zero_()
    return monitor


@pytest.mark.parametrize("size", [1, 3])
def test_windows_separate_future_target_and_align_actions_within_episodes(size: int) -> None:
    monitor = fitted_monitor(size)
    first = torch.arange(40, dtype=torch.float32).reshape(5, 8)
    second = first + 100
    controls = torch.tensor([3, 0, 1, 2])
    observations, actions, targets = monitor.windows([(first, controls), (second, controls)])
    expected = [(sensors, i) for sensors in (first, second) for i in range(5 - size)]
    torch.testing.assert_close(
        observations, torch.stack([sensors[i : i + size] for sensors, i in expected])
    )
    torch.testing.assert_close(targets, torch.stack([sensors[i + size] for sensors, i in expected]))
    torch.testing.assert_close(
        actions.argmax(dim=2), torch.stack([controls[i : i + size] for _, i in expected])
    )
    assert actions.shape == (len(expected), size, 4)
    with pytest.raises(ValueError, match="No complete prediction"):
        monitor.windows([(first[:size], controls[: size - 1])])


def test_online_inputs_match_offline_and_never_include_current_target() -> None:
    monitor = fitted_monitor()
    sensors = torch.arange(48, dtype=torch.float32).reshape(6, 8)
    controls = torch.tensor([3, 0, 1, 2, 0])
    expected = monitor.windows([(sensors, controls)])
    assert monitor.reset(sensors[0].numpy()) == Prediction(0.0, False)
    with patch.object(monitor, "scores", return_value=torch.tensor([2.0])) as score:
        for step in range(1, 6):
            result = monitor.step(int(controls[step - 1]), sensors[step].numpy())
            if step < 3:
                assert result == Prediction(0.0, False)
                score.assert_not_called()
            else:
                assert result == Prediction(2.0, True)
                for actual, offline in zip(score.call_args.args, expected, strict=True):
                    torch.testing.assert_close(actual, offline[step - 3 : step - 2])
        monitor.reset(sensors[0].numpy())
        assert monitor.step(0, sensors[1].numpy()) == Prediction(0.0, False)
        assert score.call_count == 3


def test_score_standardizes_all_eight_features_and_alarm_is_strict_and_not_latched() -> None:
    monitor = fitted_monitor(1)
    monitor.mean = torch.full((8,), 2.0)
    monitor.scale = torch.full((8,), 2.0)
    monitor.reset(np.full(8, 4, dtype=np.float32))
    assert monitor.step(0, np.full(8, 4, dtype=np.float32)) == Prediction(1.0, False)
    assert monitor.step(0, np.full(8, 6, dtype=np.float32)) == Prediction(4.0, True)
    assert monitor.step(0, np.full(8, 2, dtype=np.float32)) == Prediction(0.0, False)
    contacts = np.full(8, 2, dtype=np.float32)
    contacts[6:] = 10
    assert monitor.step(0, contacts) == Prediction(4.0, True)


@pytest.mark.parametrize("score_window", [1, 4])
def test_calibration_weights_episodes_equally_and_includes_short_episodes(
    score_window: int,
) -> None:
    monitor = fitted_monitor(score_window=score_window)
    episodes: list[Trajectory] = [
        (torch.ones(4, 8), torch.zeros(3, dtype=torch.long)),
        (torch.full((20, 8), 2.0), torch.zeros(19, dtype=torch.long)),
        (torch.full((3, 8), 100.0), torch.zeros(2, dtype=torch.long)),
    ]
    monitor.reset(np.ones(8, dtype=np.float32))
    with patch.object(predictor, "healthy_episodes", return_value=episodes):
        monitor.calibrate(cast(Agent, Mock()))
    expected = torch.quantile(
        torch.tensor([1.0 / score_window, 4.0, 0.0]), monitor.config.threshold_quantile
    )
    assert monitor.threshold == expected.item()
    assert not monitor.observations and not monitor.actions
    assert monitor.prediction == Prediction(0.0, False)


def test_training_is_reproducible_uses_healthy_split_and_roundtrips_checkpoint(
    tmp_path: Path,
) -> None:
    generator = torch.Generator().manual_seed(7)
    sensors = torch.randn(12, 8, generator=generator)
    sensors[:, 7] = 0  # A constant contact channel must not divide by zero.
    training: list[Trajectory] = [(sensors, torch.arange(11) % 4)]
    calibration: list[Trajectory] = [(sensors + 0.5, torch.arange(11) % 4)]
    config = PredictorConfig(window_size=3, hidden_size=8, epochs=2, batch_size=4, score_window=1)
    agent = cast(Agent, Mock())
    torch.manual_seed(config.model_seed)  # pyright: ignore[reportUnknownMemberType]
    monitor = PredictorMonitor(config)
    initial = {name: value.clone() for name, value in monitor.model.state_dict().items()}
    with patch.object(
        predictor, "healthy_episodes", side_effect=[training, calibration]
    ) as collect:
        monitor.train(agent)
    assert collect.call_args_list[0].args == (agent, config.train_episodes, config.train_seed)
    assert collect.call_args_list[1].args == (
        agent,
        config.calibration_episodes,
        config.calibration_seed,
    )
    torch.testing.assert_close(monitor.mean, sensors.mean(dim=0))
    assert monitor.scale[7].item() == pytest.approx(1e-8)
    with torch.inference_mode():
        x, a, y = monitor.windows(training)
        expected_scale = (monitor.model(x, a) - y).square().mean(dim=0).sqrt().clamp_min(1e-8)
    torch.testing.assert_close(monitor.error_scale, expected_scale)
    assert any(
        not torch.equal(initial[name], value) for name, value in monitor.model.state_dict().items()
    )
    scores = monitor.scores(*monitor.windows(calibration))
    assert torch.isfinite(scores).all()
    assert monitor.threshold == scores.max().item()
    with patch.object(predictor, "healthy_episodes", side_effect=[training, calibration]):
        repeated = PredictorMonitor(config)
        repeated.train(agent)
    torch.testing.assert_close(
        scores, repeated.scores(*repeated.windows(calibration)), rtol=0, atol=0
    )
    path = tmp_path / "monitor.pt"
    monitor.save(path)
    loaded = PredictorMonitor.load(path)
    assert loaded.config == config and loaded.threshold == monitor.threshold
    torch.testing.assert_close(loaded.error_scale, monitor.error_scale)
    assert not loaded.observations and not loaded.actions
    torch.testing.assert_close(scores, loaded.scores(*loaded.windows(calibration)), rtol=0, atol=0)
    protocol: Monitor = loaded
    assert protocol.reset(sensors[0].numpy()) == monitor.reset(sensors[0].numpy())
    for i in range(1, 6):
        assert protocol.step(0, sensors[i].numpy()) == monitor.step(0, sensors[i].numpy())


def test_network_uses_actions_and_is_deterministic() -> None:
    torch.manual_seed(42)  # pyright: ignore[reportUnknownMemberType]
    model = NextObservationPredictor(PredictorConfig(window_size=3, hidden_size=8))
    observations = torch.ones(1, 3, 8)
    actions = torch.zeros(1, 3, 4)
    first = model(observations, actions)
    torch.testing.assert_close(first, model(observations, actions), rtol=0, atol=0)
    assert first.shape == (1, 8)
    assert not torch.equal(first, model(observations, actions + 1))


def test_training_entry_point_records_predictor_settings_and_evaluation_loads_it(
    tmp_path: Path,
) -> None:
    with (
        patch.object(train_monitor, "load_agent"),
        patch.object(PredictorMonitor, "train"),
        patch.object(PredictorMonitor, "save"),
        patch.object(PredictorMonitor, "threshold", 1.25, create=True),
    ):
        path = train_monitor.train(tmp_path / "agent.zip", "predictor")
    settings = json.loads((path.parent / "settings.json").read_text())
    assert settings["monitor"] == "PredictorMonitor"
    assert settings["features"] == "observation[:]"
    assert settings["window_size"] == 16
    assert settings["score_window"] == 32
    assert settings["threshold"] == 1.25
    fitted_monitor().save(path)
    with (
        patch.object(PredictorMonitor, "load") as load,
        patch.object(evaluate_monitor, "load_agent"),
        patch.object(evaluate_monitor, "evaluate") as evaluate,
    ):
        evaluate_monitor.evaluate_saved(tmp_path / "agent.zip")
    load.assert_called_once_with(path)
    assert evaluate.call_args.args[0] is load.return_value


def test_score_normalizes_each_channels_healthy_prediction_error() -> None:
    monitor = fitted_monitor(1)
    monitor.error_scale = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.float32)
    observations = torch.zeros(2, 1, 8)
    actions = torch.zeros(2, 1, 4)
    targets = torch.stack((monitor.error_scale, monitor.error_scale * 2))
    torch.testing.assert_close(
        monitor.scores(observations, actions, targets), torch.tensor([1.0, 4.0])
    )


def test_episode_scores_match_online_smoothing_and_reset_clears_all_history() -> None:
    monitor = fitted_monitor(2, score_window=4)
    sensors = torch.arange(7, dtype=torch.float32).unsqueeze(1).expand(-1, 8)
    actions = torch.zeros(6, dtype=torch.long)
    expected = torch.tensor([0.0, 0.0, 1.0, 3.25, 7.25, 13.5, 21.5])
    torch.testing.assert_close(monitor.episode_scores((sensors, actions)), expected)
    for _ in range(2):
        assert monitor.reset(sensors[0].numpy()) == Prediction(0.0, False)
        for step in range(1, 7):
            result = monitor.step(0, sensors[step].numpy())
            assert result.score == pytest.approx(expected[step].item())
            assert result.alarm == (expected[step].item() > monitor.threshold)
    torch.testing.assert_close(monitor.episode_scores((sensors[:2], actions[:1])), torch.zeros(2))


def test_legacy_checkpoint_keeps_original_score_and_threshold(tmp_path: Path) -> None:
    monitor = fitted_monitor(1)
    path = tmp_path / "legacy.pt"
    monitor.save(path)
    checkpoint = torch.load(path, weights_only=True)
    del checkpoint["error_scale"]
    del checkpoint["config"]["score_window"]
    torch.save(checkpoint, path)
    loaded = PredictorMonitor.load(path)
    assert loaded.config.score_window == 1
    assert loaded.threshold == monitor.threshold
    observation = np.full(8, 2, dtype=np.float32)
    loaded.reset(observation)
    assert loaded.step(0, observation) == Prediction(4.0, True)
