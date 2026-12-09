"""Monitor math, observation-only inference, and episode-local evaluation semantics."""

import csv
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pytest

from noisy_rl import evaluate_monitor
from noisy_rl.agent import Agent
from noisy_rl.evaluate_monitor import (
    OUTCOME_STYLES,
    Outcome,
    Trace,
    score_figure,
    summarize_episode,
)
from noisy_rl.faults import SENSORS, Observation, SensorFault
from noisy_rl.monitor import Monitor, Prediction
from noisy_rl.monitors import mahalanobis
from noisy_rl.monitors.mahalanobis import MahalanobisMonitor


def fitted_monitor() -> MahalanobisMonitor:
    monitor = MahalanobisMonitor()
    monitor.mean = np.zeros(6)
    monitor.scale = np.ones(6)
    monitor.precision = np.eye(6)
    monitor.threshold = 5.0
    return monitor


def test_score_uses_only_six_sensors_and_alarm_is_strict_and_not_latched() -> None:
    monitor = fitted_monitor()
    observation = np.array([3, 4, 0, 0, 0, 0, 100, -100], dtype=np.float32)
    assert monitor.reset(observation) == Prediction(5.0, False)
    observation[0] = 4
    assert monitor.step(0, observation).alarm
    assert monitor.prediction.score == pytest.approx(np.sqrt(32))
    assert monitor.step(3, np.zeros(8, dtype=np.float32)) == Prediction(0.0, False)
    assert monitor.reset(np.zeros(8, dtype=np.float32)) == Prediction(0.0, False)


def test_training_separates_fit_and_calibration_and_regularizes_covariance() -> None:
    rng = np.random.default_rng(42)
    training = rng.normal(size=(100, 6))
    training[:, 5] = 2.0  # Regularization must handle a constant healthy channel.
    calibration = rng.normal(size=(50, 6))
    calibration[:, 5] = 2.0
    agent = cast(Agent, Mock())
    with patch.object(
        mahalanobis,
        "healthy_episodes",
        side_effect=[[training], [calibration[:1], calibration[1:]]],
    ) as collect:
        monitor = MahalanobisMonitor()
        monitor.train(agent)
    assert collect.call_args_list[0].args == (
        agent,
        mahalanobis.TRAIN_EPISODES,
        mahalanobis.TRAIN_SEED,
    )
    assert collect.call_args_list[1].args == (
        agent,
        mahalanobis.CALIBRATION_EPISODES,
        mahalanobis.CALIBRATION_SEED,
    )
    np.testing.assert_allclose(monitor.mean, training.mean(axis=0))
    covariance = np.cov((training - monitor.mean) / monitor.scale, rowvar=False)
    np.testing.assert_allclose(
        (covariance + mahalanobis.COVARIANCE_REGULARIZATION * np.eye(6)) @ monitor.precision,
        np.eye(6),
        atol=1e-12,
    )
    assert monitor.threshold == pytest.approx(
        np.quantile(
            [monitor.scores(calibration[:1]).max(), monitor.scores(calibration[1:]).max()],
            mahalanobis.THRESHOLD_QUANTILE,
        )
    )


def test_saved_monitor_preserves_scores_and_threshold(tmp_path: Path) -> None:
    monitor = fitted_monitor()
    path = tmp_path / "monitor"
    monitor.save(path)
    loaded = Monitor.load(path)
    assert isinstance(loaded, MahalanobisMonitor)
    observation = np.arange(8, dtype=np.float32)
    assert loaded.reset(observation) == monitor.reset(observation)
    assert loaded.threshold == monitor.threshold


@pytest.mark.parametrize("onset", [0, 2, 6, None])
def test_onset_accounting_includes_reset_and_excludes_unexposed_episodes(
    onset: int | None,
) -> None:
    traces = [Trace("case", 0, 42, step, float(step), step in (0, 3)) for step in range(5)]
    episode = summarize_episode(traces, onset, "timeout")
    assert episode.first_alarm == 0
    expected_delay = 0 if onset == 0 else 1 if onset == 2 else None
    assert episode.detection_delay == expected_delay


@pytest.mark.parametrize("outcome", ["landed", "crash_or_outside", "timeout"])
def test_score_plot_marks_threshold_fault_onset_and_episode_outcome(outcome: Outcome) -> None:
    traces = [Trace("noise", 0, 42, step, float(step), step > 2) for step in range(5)]
    episode = summarize_episode(traces, 2, outcome)
    figure = score_figure(traces, [episode], 2.5)
    ax = figure.axes[0]
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), np.arange(5))
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), [2.5, 2.5])
    np.testing.assert_array_equal(ax.lines[2].get_xdata(), [2, 2])
    np.testing.assert_array_equal(ax.lines[3].get_xdata(), [3, 3])
    assert ax.lines[3].get_label() == "First monitor alarm"
    np.testing.assert_array_equal(ax.lines[4].get_xdata(), [4, 4])
    label, color, marker = OUTCOME_STYLES[outcome]
    assert ax.lines[4].get_color() == color
    assert ax.lines[5].get_marker() == marker
    assert f"{label} at step 4" in ax.get_title()


@pytest.mark.parametrize("first_alarm", [None, 0, 1, 3])
def test_score_plot_marks_first_alarm_even_before_fault_onset(
    first_alarm: int | None,
) -> None:
    traces = [
        Trace("noise", 0, 42, step, float(step), first_alarm is not None and step >= first_alarm)
        for step in range(5)
    ]
    episode = summarize_episode(traces, 2, "timeout")
    figure = score_figure(traces, [episode], 2.5)
    markers = [line for line in figure.axes[0].lines if line.get_label() == "First monitor alarm"]
    if first_alarm is None:
        assert not markers
    else:
        assert len(markers) == 1
        np.testing.assert_array_equal(markers[0].get_xdata(), [first_alarm, first_alarm])
        assert markers[0].get_color() == "tab:purple"
        assert markers[0].get_linestyle() == "--"


class ShortLander(gym.Env[Observation, int]):
    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-100, 100, (8,), dtype=np.float32)
        self.action_space = cast(gym.Space[int], gym.spaces.Discrete(4))
        self.steps = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        return np.full(8, self.steps, dtype=np.float32), -123.0, self.steps == 4, False, {}


class CountingMonitor(MahalanobisMonitor):
    threshold = 2.0
    prediction = Prediction(0.0, False)

    def __init__(self) -> None:
        self.resets = 0
        self.actions: list[int] = []

    def train(self, agent: Agent) -> None:
        raise NotImplementedError

    def reset(self, observation: Observation) -> Prediction:
        self.resets += 1
        self.prediction = Prediction(float(observation[0]), observation[0] > self.threshold)
        return self.prediction

    def step(self, action: int, observation: Observation) -> Prediction:
        self.actions.append(action)
        self.prediction = Prediction(float(observation[0]), observation[0] > self.threshold)
        return self.prediction


def test_rollout_resets_monitor_and_passes_degraded_observations_and_actions() -> None:
    monitor = CountingMonitor()
    with (
        patch.object(evaluate_monitor, "EPISODES", 2),
        patch.object(evaluate_monitor, "choose_action", return_value=3),
    ):
        traces, episodes = evaluate_monitor.rollout(
            monitor,
            cast(Agent, Mock()),
            SensorFault(ShortLander(), "failure", onset_range=(2, 2), sensor=0),
            "x",
        )
    assert monitor.resets == 2
    assert monitor.actions == [3] * 8
    assert [row.score for row in traces] == [0, 1, 2, 2, 2] * 2
    assert all(row.onset == 2 and row.detection_delay is None for row in episodes)
    assert all(row.outcome == "crash_or_outside" for row in episodes)


@pytest.mark.parametrize(
    ("reward", "terminated", "truncated", "expected"),
    [
        (100.0, True, False, "landed"),
        (-100.0, True, False, "crash_or_outside"),
        (0.0, False, True, "timeout"),
        (100.0, True, True, "landed"),
        (100.0, False, True, "landed"),
    ],
)
def test_rollout_classifies_terminal_outcomes(
    reward: float,
    terminated: bool,
    truncated: bool,
    expected: Outcome,
) -> None:
    base_env = ShortLander()
    env = SensorFault(base_env, "healthy")
    with (
        patch.object(evaluate_monitor, "EPISODES", 1),
        patch.object(evaluate_monitor, "choose_action", return_value=0),
        patch.object(
            base_env,
            "step",
            return_value=(np.zeros(8, dtype=np.float32), reward, terminated, truncated, {}),
        ),
    ):
        _, episodes = evaluate_monitor.rollout(
            CountingMonitor(), cast(Agent, Mock()), env, "healthy"
        )
    assert episodes[0].length == 1
    assert episodes[0].outcome == expected


def test_evaluation_saves_separate_fault_cases_and_shared_healthy_baseline(tmp_path: Path) -> None:
    with (
        patch.object(evaluate_monitor, "EPISODES", 1),
        patch.object(evaluate_monitor, "ONSET_RANGE", (2, 2)),
        patch.object(evaluate_monitor, "make_lander", side_effect=ShortLander),
        patch.object(evaluate_monitor, "choose_action", return_value=0),
    ):
        output = evaluate_monitor.evaluate(
            fitted_monitor(), cast(Agent, Mock()), tmp_path / "evaluation"
        )
    for case, conditions in (
        ("noise", {"healthy", "noise"}),
        ("failure", {"healthy", *SENSORS}),
    ):
        with (output / case / "episodes.csv").open(newline="") as file:
            episodes = list(csv.DictReader(file))
        assert {row["condition"] for row in episodes} == conditions
        assert all(row["outcome"] == "crash_or_outside" for row in episodes)
        assert all((output / case / f"scores_{name}.png").exists() for name in conditions)
    assert (output / "settings.json").exists()
    assert all(
        (output / f"{name}.png").exists() for name in ("summary", "summary_sensor", "delays")
    )
