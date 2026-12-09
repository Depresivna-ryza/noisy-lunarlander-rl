import csv
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.monitor import Monitor

from noisy_rl.faults import EpisodeOutcome, Observation, SensorFault, summarize_outcomes


class CounterEnv(gym.Env[Observation, int]):
    """Predictable observations make onset and reset behavior observable."""

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1000, 1000, (8,), dtype=np.float32)
        self.action_space = cast(gym.Space[int], gym.spaces.Discrete(4))
        self.value = 0

    def observation(self) -> Observation:
        return np.array([self.value] * 6 + [0, 1], dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.value = 100
        return self.observation(), {}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        self.value += 1
        return self.observation(), 1.0, False, False, {}


@pytest.mark.parametrize(
    ("reward", "terminated", "truncated", "expected"),
    [
        (100, True, False, "landed"),
        (100, False, True, "landed"),
        (100, True, True, "landed"),
        (-100, True, False, "crash_or_outside"),
        (0, True, True, "crash_or_outside"),
        (0, False, True, "timeout"),
    ],
)
def test_shared_environment_classifies_landing_reward_before_terminal_flags(
    reward: float,
    terminated: bool,
    truncated: bool,
    expected: str,
) -> None:
    base = CounterEnv()
    env = SensorFault(base, "healthy")
    env.reset()
    with patch.object(
        base,
        "step",
        return_value=(
            base.observation(),
            reward,
            terminated,
            truncated,
            {"other": 123},
        ),
    ):
        _, actual_reward, actual_terminated, actual_truncated, info = env.step(0)
    assert (actual_reward, actual_terminated, actual_truncated) == (reward, terminated, truncated)
    assert info == {"other": 123, "outcome": expected, "is_success": expected == "landed"}


def test_landing_reward_is_remembered_until_episode_end_and_cleared_on_reset() -> None:
    base = CounterEnv()
    env = EpisodeOutcome(base)
    env.reset()
    with patch.object(
        base,
        "step",
        side_effect=[
            (base.observation(), 100, False, False, {}),
            (base.observation(), 0, False, True, {}),
            (base.observation(), 0, False, True, {}),
        ],
    ):
        assert "outcome" not in env.step(0)[-1]
        assert env.step(0)[-1]["outcome"] == "landed"
        env.reset()
        assert env.step(0)[-1]["outcome"] == "timeout"


def test_training_monitor_persists_shared_landing_outcome(tmp_path: Path) -> None:
    base = CounterEnv()
    env = Monitor(
        EpisodeOutcome(base),
        filename=str(tmp_path / "train"),
        info_keywords=("outcome", "is_success"),
    )
    env.reset()  # pyright: ignore[reportUnknownMemberType]
    with patch.object(base, "step", return_value=(base.observation(), 100, False, True, {})):
        env.step(0)
    env.close()
    with (tmp_path / "train.monitor.csv").open() as file:
        next(file)
        row = next(csv.DictReader(file))
    assert row["outcome"] == "landed"
    assert row["is_success"] == "True"


def test_shared_outcome_rates_accept_legacy_rest_outcomes() -> None:
    summary = summarize_outcomes(["landed", "rest", "crash_or_outside", "timeout"])
    assert summary.counts == (2, 1, 1)
    assert summary.rates == (0.5, 0.25, 0.25)


def test_failure_starts_at_onset_and_resets_each_episode() -> None:
    env = SensorFault(CounterEnv(), "failure", onset_range=(2, 2), sensor=3)
    env.reset()
    first, *_ = env.step(0)
    assert first[3] == 101
    env.step(0)
    observation, *_ = env.step(0)
    np.testing.assert_array_equal(observation, [103, 103, 103, 102, 103, 103, 0, 1])
    observation, _ = env.reset()
    assert env.steps == 0
    assert observation[3] == 100
    assert observation[0] == 100
    observation, *_ = env.step(0)
    assert observation[3] == 101
    env.step(0)
    observation, *_ = env.step(0)
    assert observation[3] == 102


def test_noise_age_restarts_each_episode_and_preserves_contacts() -> None:
    env = SensorFault(CounterEnv(), "noise", onset_range=(2, 2), growth_rate=0.1)
    env.reset()
    env.step(0)
    observation, *_ = env.step(0)
    np.testing.assert_array_equal(observation[:6], [102] * 6)
    assert env.sigma == 0
    env.step(0)
    assert env.sigma == 0.1
    observation, _ = env.reset()
    assert env.steps == 0
    assert env.sigma == 0
    np.testing.assert_array_equal(observation[6:], [0, 1])
    assert observation.dtype == np.float32
    np.testing.assert_array_equal(observation[:6], np.full(6, 100))


def test_identical_fault_seeds_reproduce_random_onset_sensor_and_noise() -> None:
    left = SensorFault(CounterEnv(), "noise", seed=12, onset_range=(0, 3), fixed_sigma=0.5)
    right = SensorFault(CounterEnv(), "noise", seed=12, onset_range=(0, 3), fixed_sigma=0.5)
    left.reset()
    right.reset()
    assert left.onset == right.onset
    assert left.sensor == right.sensor
    for _ in range(10):
        np.testing.assert_array_equal(left.step(0)[0], right.step(0)[0])


def test_healthy_observations_are_unchanged() -> None:
    env = SensorFault(CounterEnv(), "healthy", onset_range=(0, 0))
    observation, _ = env.reset()
    np.testing.assert_array_equal(observation, [100] * 6 + [0, 1])
    observation, *_ = env.step(0)
    np.testing.assert_array_equal(observation, [101] * 6 + [0, 1])


def test_episode_seed_replays_fault_and_reset_resamples() -> None:
    env = SensorFault(CounterEnv(), "failure", onset_range=(0, 100))
    draws: set[tuple[int, int]] = set()
    for seed in range(10):
        env.reset(seed=seed)
        draws.add((env.onset, env.sensor))
        onset, sensor = env.onset, env.sensor
        env.step(0)
        env.reset(seed=seed)
        assert (env.onset, env.sensor) == (onset, sensor)
        assert env.frozen_value is None or env.onset == 0
    assert len(draws) > 1


def test_fixed_noise_restarts_immediately_at_zero_onset() -> None:
    env = SensorFault(CounterEnv(), "noise", onset_range=(0, 0), fixed_sigma=0.5)
    first, _ = env.reset(seed=42)
    env.step(0)
    second, _ = env.reset(seed=42)
    assert env.steps == 0
    assert env.sigma == 0.5
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(second[:6], np.full(6, 100))


def test_pink_noise_is_correlated_deterministic_and_preserves_contacts() -> None:
    left = SensorFault(
        CounterEnv(),
        "noise",
        seed=42,
        onset_range=(0, 0),
        fixed_sigma=0.5,
        pink_noise=True,
    )
    right = SensorFault(
        CounterEnv(),
        "noise",
        seed=42,
        onset_range=(0, 0),
        fixed_sigma=0.5,
        pink_noise=True,
    )
    left_observation, _ = left.reset()
    right.reset()

    left_samples: list[float] = []
    right_samples: list[float] = []
    for _ in range(20):
        left_observation, *_ = left.step(0)
        right_observation, *_ = right.step(0)
        left_samples.append(float(left_observation[0]))
        right_samples.append(float(right_observation[0]))

    np.testing.assert_array_equal(left_observation[6:], [0, 1])
    np.testing.assert_allclose(left_samples, right_samples)
    assert np.mean(np.diff(left_samples) ** 2) < np.var(left_samples)
