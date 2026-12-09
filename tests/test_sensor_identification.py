"""Alarm-time attribution, detected-only accuracy, and full-episode evaluation."""

import csv
import json
from pathlib import Path
from typing import cast
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
import torch
from matplotlib.patches import Rectangle

from noisy_rl import evaluate_sensor_identification as identification
from noisy_rl.agent import Agent
from noisy_rl.evaluate_sensor_identification import (
    Episode,
    classification_metrics,
    identify,
    report_figure,
)
from noisy_rl.faults import SENSORS, Observation
from noisy_rl.monitor import Prediction
from noisy_rl.monitors.predictor import PredictorConfig, PredictorMonitor


def fitted_monitor() -> PredictorMonitor:
    monitor = PredictorMonitor(PredictorConfig(window_size=2, hidden_size=8, score_window=2))
    monitor.mean = torch.zeros(8)
    monitor.scale = torch.ones(8)
    monitor.threshold = 0.1
    with torch.no_grad():
        for parameter in monitor.model.parameters():
            parameter.zero_()
    return monitor


def test_identification_uses_alarm_rolling_history_and_excludes_contact_candidates() -> None:
    monitor = fitted_monitor()
    observations = torch.zeros(6, 8)
    observations[2:4, 0] = 100  # Older errors outside the alarm's rolling window.
    observations[4:, 3] = 3
    observations[4:, 6:] = 1000  # Contacts still cannot be a frozen-sensor guess.
    assert identify(monitor, (observations, torch.zeros(5, dtype=torch.long))) == "vy"


def test_identification_uses_normalized_feature_errors() -> None:
    monitor = fitted_monitor()
    monitor.error_scale[3] = 10
    observations = torch.zeros(5, 8)
    observations[2:, 0] = 1
    observations[2:, 3] = 3  # Larger raw residual, but smaller normalized error.
    assert identify(monitor, (observations, torch.zeros(4, dtype=torch.long))) == "x"


def examples() -> list[Episode]:
    return [
        Episode("x", 0, 100, 200, "x", 110, False),
        Episode("x", 1, 101, 200, "y", 120, False),
        Episode("y", 0, 100, 200, "y", 120, False),
        Episode("vx", 0, 100, 200, "vx", None, False),
        Episode("vy", 0, 100, 90, None, None, False),
    ]


def test_accuracy_and_confusion_matrix_include_only_detected_faults() -> None:
    report = classification_metrics(examples())
    assert report.accuracy == pytest.approx(2 / 3)
    assert report.confusion_matrix[0] == [1, 1, 0, 0, 0, 0]
    assert report.confusion_matrix[1] == [0, 1, 0, 0, 0, 0]
    assert sum(map(sum, report.confusion_matrix)) == 3
    assert report.per_sensor[0].accuracy == 0.5
    assert report.per_sensor[0].support == 2
    assert report.per_sensor[1].accuracy == 1
    assert report.per_sensor[2].support == 0
    assert report.per_sensor[2].accuracy is None


def test_empty_classification_is_reported_as_unavailable() -> None:
    report = classification_metrics([])
    assert report.accuracy is None
    assert sum(map(sum, report.confusion_matrix)) == 0
    assert identification.percentage(report.accuracy) == "N/A"


def test_plot_has_one_confusion_matrix_and_six_accuracy_bars() -> None:
    figure = report_figure(examples())
    assert len(figure.axes) == 2
    confusion, accuracy = figure.axes
    assert confusion.get_ylabel() == "True frozen sensor"
    assert confusion.get_xlabel() == "Predicted sensor"
    values = confusion.images[0].get_array()
    assert values is not None
    assert values.shape == (6, 6)
    assert values[0, 1] == 0.5
    assert "66.7%" in confusion.get_title()
    assert [tick.get_text() for tick in confusion.get_xticklabels()] == list(SENSORS)
    assert len(accuracy.patches) == 6
    first, second = accuracy.patches[:2]
    assert isinstance(first, Rectangle) and isinstance(second, Rectangle)
    assert first.get_height() == 0.5
    assert second.get_height() == 1
    assert "N/A\n0/0" in [text.get_text() for text in accuracy.texts]
    assert accuracy.get_ylabel() == "Accuracy"
    empty = report_figure([])
    assert "N/A" in empty.axes[0].get_title()


def test_rollout_runs_full_episodes_and_identifies_once_at_first_post_onset_alarm() -> None:
    monitor = fitted_monitor()
    env = Mock()
    env.reset.return_value = (np.zeros(8, dtype=np.float32), {})
    steps: list[tuple[Observation, float, bool, bool, dict[str, object]]] = [
        (np.full(8, step, dtype=np.float32), 0.0, step == 6, False, {}) for step in range(1, 7)
    ]
    env.step.side_effect = steps * 2
    alarms = [
        Prediction(0, False),
        Prediction(1, True),
        Prediction(0, False),
        Prediction(1, True),
        Prediction(1, True),
        Prediction(0, False),
    ]
    with (
        patch.object(identification, "EPISODES", 2),
        patch.object(identification, "ONSET", 3),
        patch.object(identification, "make_lander") as make,
        patch.object(identification, "SensorFault", return_value=env) as fault,
        patch.object(identification, "choose_action", return_value=3),
        patch.object(monitor, "reset", wraps=monitor.reset) as reset,
        patch.object(monitor, "step", side_effect=alarms * 2) as score,
        patch.object(identification, "identify", return_value="vy") as guess,
    ):
        episodes = identification.rollout(monitor, cast(Agent, Mock()), 4)
    fault.assert_called_once_with(make.return_value, "failure", onset_range=(3, 3), sensor=4)
    assert env.reset.call_args_list == [call(seed=identification.SEED + i) for i in range(2)]
    assert env.step.call_args_list == [call(3)] * 12
    assert reset.call_count == 2 and score.call_count == 12
    assert guess.call_count == 2
    for invocation in guess.call_args_list:
        observations, actions = invocation.args[1]
        assert observations.shape == (5, 8)  # Only history through the alarm at step 4.
        torch.testing.assert_close(observations[-1], torch.full((8,), 4.0))
        assert actions.tolist() == [3] * 4
    assert all(row.last_step == 6 and row.first_alarm == 4 for row in episodes)
    assert all(row.sensor == "angle" and row.predicted_sensor == "vy" for row in episodes)
    assert all(row.pre_onset_alarm for row in episodes)
    env.close.assert_called_once()


def test_missed_fault_never_gets_a_sensor_guess() -> None:
    monitor = fitted_monitor()
    monitor.threshold = float("inf")
    env = Mock()
    env.reset.return_value = (np.zeros(8, dtype=np.float32), {})
    env.step.return_value = (np.ones(8, dtype=np.float32), 0.0, True, False, {})
    with (
        patch.object(identification, "EPISODES", 1),
        patch.object(identification, "ONSET", 0),
        patch.object(identification, "make_lander"),
        patch.object(identification, "SensorFault", return_value=env),
        patch.object(identification, "choose_action", return_value=0),
        patch.object(identification, "identify") as guess,
    ):
        episodes = identification.rollout(monitor, cast(Agent, Mock()), 0)
    guess.assert_not_called()
    assert episodes[0].predicted_sensor is None
    assert episodes[0].first_alarm is None
    assert classification_metrics(episodes).accuracy is None


def test_evaluation_saves_only_detected_predictions_and_accuracy_metrics(tmp_path: Path) -> None:
    cases = [
        [
            Episode(sensor, 0, 100, 200, sensor, 110, False),
            Episode(sensor, 1, 101, 200, None, None, False),
        ]
        for sensor in SENSORS
    ]
    with (
        patch.object(identification, "EPISODES", 2),
        patch.object(identification, "rollout", side_effect=cases),
    ):
        output = identification.evaluate(fitted_monitor(), cast(Agent, Mock()), tmp_path / "report")
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["total_episodes"] == 12
    assert metrics["evaluated_episodes"] == 6
    assert metrics["excluded_episodes"] == 6
    assert metrics["accuracy"] == 1
    assert "forced_identification" not in metrics
    assert len(metrics["confusion_matrix"][0]) == 6
    with (output / "episodes.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6
    assert {row["sensor"] for row in rows} == set(SENSORS)
    assert all(row["first_alarm"] == "110" for row in rows)
    assert (output / "classification.png").stat().st_size > 0
    settings = json.loads((output / "settings.json").read_text())
    assert settings["onset"] == identification.ONSET
    assert "evaluation_steps" not in settings


def test_saved_evaluation_selects_latest_predictor_and_skips_newer_vae(tmp_path: Path) -> None:
    older = tmp_path / "predictor" / "001"
    newer = tmp_path / "vae" / "002"
    fitted_monitor().save(older)
    newer.mkdir(parents=True)
    (newer / "settings.json").write_text('{"monitor": "vae"}')
    with (
        patch.object(identification, "load_agent"),
        patch.object(identification, "evaluate") as evaluate,
    ):
        result = identification.evaluate_saved(tmp_path / "agent.zip")
    assert result is evaluate.return_value
    assert isinstance(evaluate.call_args.args[0], PredictorMonitor)
    assert evaluate.call_args.args[2].parent == older


def test_saved_identification_accepts_explicit_predictor_folder(tmp_path: Path) -> None:
    folder = tmp_path / "predictor" / "001"
    fitted_monitor().save(folder)
    with (
        patch.object(identification, "load_agent"),
        patch.object(identification, "evaluate") as evaluate,
    ):
        identification.evaluate_saved(tmp_path / "agent.zip", folder)
    assert isinstance(evaluate.call_args.args[0], PredictorMonitor)
    assert evaluate.call_args.args[2].parent == folder
