import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.env_util import make_vec_env

from noisy_rl import evaluate
from noisy_rl.agent import new_agent
from noisy_rl.faults import SENSORS, Observation, make_lander
from noisy_rl.plot import EXPERIMENTS


class ShortEpisode(gym.Env[Observation, int]):
    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1000, 1000, (8,), dtype=np.float32)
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
        return np.full(8, self.steps, dtype=np.float32), 1.0, self.steps == 4, False, {}


def test_evaluation_runs_all_sweeps_with_episode_local_faults(tmp_path: Path) -> None:
    with (
        patch.object(evaluate, "EPISODES", 2),
        patch.object(evaluate, "WORKERS", 1),
        patch.object(evaluate, "load_agent"),
        patch.object(evaluate, "choose_action", return_value=0),
        patch.object(evaluate, "make_lander", side_effect=ShortEpisode),
        patch.object(evaluate, "PINK_NOISE", False),
    ):
        output = evaluate.evaluate(tmp_path / "agent.zip")
    with output.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert Counter(row["experiment"] for row in rows) == {
        "healthy": 2,
        "noise_growth": 2 * len(evaluate.GROWTH_RATES),
        "noise_fixed": 2 * len(evaluate.NOISE_LEVELS),
        "failure_sensor": 2 * len(SENSORS),
        "noise_onset": 2 * len(evaluate.ONSET_RANGES),
        "failure_onset": 2 * len(evaluate.ONSET_RANGES),
        "noise_growth_fixed_onset": 2 * evaluate.FIXED_ONSET_GROWTH_SAMPLES,
        "fault_onset_heatmap": 2 * 8 * len(evaluate.HEATMAP_ONSET_RANGES),
    }
    assert {row["condition"] for row in rows if row["experiment"] == "failure_sensor"} == set(
        SENSORS
    )
    for experiment in EXPERIMENTS:
        selected = [row for row in rows if row["experiment"] == experiment]
        for condition in {row["condition"] for row in selected}:
            group = [row for row in selected if row["condition"] == condition]
            assert [int(row["seed"]) for row in group] == [evaluate.SEED, evaluate.SEED + 1]
    for row in rows:
        assert int(row["length"]) == 4
        onset = int(row["onset"])
        if row["experiment"].startswith("noise"):
            sigma = (
                float(row["fixed_sigma"])
                if row["fixed_sigma"]
                else float(row["growth_rate"]) * max(0, 4 - onset)
            )
            assert float(row["sigma_end"]) == pytest.approx(sigma if onset <= 4 else 0)
        if row["experiment"] == "failure_sensor":
            if onset <= 4:
                assert float(row["frozen_value"]) == onset
            else:
                assert row["frozen_value"] == ""
    assert (output.parent / "settings.json").exists()
    settings = json.loads((output.parent / "settings.json").read_text())
    fixed_rows = [row for row in rows if row["experiment"] == "noise_growth_fixed_onset"]
    assert {int(row["onset"]) for row in fixed_rows} == {100}
    assert {(row["onset_low"], row["onset_high"]) for row in fixed_rows} == {("100", "100")}
    rates = sorted({float(row["growth_rate"]) for row in fixed_rows})
    assert rates == settings["fixed_onset_growth_rates"] == evaluate.sample_growth_rates()
    assert len(rates) == evaluate.FIXED_ONSET_GROWTH_SAMPLES
    assert all(0.00001 <= rate <= 0.1 for rate in rates)
    assert any(rate < 0.0001 for rate in rates)
    heatmap_rows = [row for row in rows if row["experiment"] == "fault_onset_heatmap"]
    expected_ranges = (
        (0, 50),
        (50, 100),
        (100, 150),
        (150, 200),
        (200, 300),
        (300, 400),
        (400, 500),
        (500, 1000),
    )
    assert evaluate.HEATMAP_ONSET_RANGES == expected_ranges
    for low, high in expected_ranges:
        bucket = [
            row
            for row in heatmap_rows
            if (int(row["onset_low"]), int(row["onset_high"])) == (low, high)
        ]
        assert Counter(row["condition"] for row in bucket) == {
            f"{name}_onset_{low}_{high}": 2 for name in ("healthy", "noise", *SENSORS)
        }
        for row in bucket:
            assert low <= int(row["onset"]) <= high
            assert int(row["seed"]) == evaluate.SEED + int(row["episode"])
            for sensor, name in enumerate(SENSORS):
                if row["condition"] == f"{name}_onset_{low}_{high}":
                    assert int(row["sensor"]) == sensor


def test_evaluation_records_pink_noise_selection(tmp_path: Path) -> None:
    with (
        patch.object(evaluate, "EPISODES", 1),
        patch.object(evaluate, "WORKERS", 1),
        patch.object(evaluate, "load_agent"),
        patch.object(evaluate, "choose_action", return_value=0),
        patch.object(evaluate, "make_lander", side_effect=ShortEpisode),
        patch.object(evaluate, "PINK_NOISE", True),
    ):
        output = evaluate.evaluate(tmp_path / "agent.zip")

    with output.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        noisy = row["experiment"].startswith("noise") or (
            row["experiment"] == "fault_onset_heatmap"
            and row["condition"].startswith("noise_onset_")
        )
        assert (row["pink_noise"] == "True") == noisy


def test_parallel_evaluation_matches_serial_rows_and_configured_seeds(tmp_path: Path) -> None:
    env = make_vec_env(make_lander, n_envs=1, seed=42)
    try:
        agent = new_agent(env, seed=42, device="cpu")
        model = tmp_path / "agent.zip"
        agent.save(model)
    finally:
        env.close()
    specifications = [
        evaluate.Condition("healthy", "healthy", "healthy"),
        evaluate.Condition(
            "noise_growth",
            "pink",
            "noise",
            onset_range=(2, 4),
            growth_rate=0.001,
            pink_noise=True,
        ),
        evaluate.Condition("failure_sensor", "x", "failure", onset_range=(2, 4), sensor=0),
    ]
    with (
        patch.object(evaluate, "conditions", return_value=specifications),
        patch.object(evaluate, "SEED", 1234),
        patch.object(evaluate, "EPISODES", 2),
    ):
        with patch.object(evaluate, "WORKERS", 1):
            serial = evaluate.evaluate(model)
        with patch.object(evaluate, "WORKERS", 2):
            parallel = evaluate.evaluate(model)
    assert parallel.read_text() == serial.read_text()
    with parallel.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [int(row["seed"]) for row in rows] == [1234, 1235] * 3
    assert [row["condition"] for row in rows] == ["healthy", "healthy", "pink", "pink", "x", "x"]
    assert json.loads((parallel.parent / "settings.json").read_text())["workers"] == 2


@pytest.mark.parametrize(("workers", "episodes"), [(0, 1), (-1, 1), (1, 0)])
def test_evaluation_rejects_nonpositive_workers_or_episodes(workers: int, episodes: int) -> None:
    with (
        patch.object(evaluate, "WORKERS", workers),
        patch.object(evaluate, "EPISODES", episodes),
        pytest.raises(ValueError, match="must be positive"),
    ):
        evaluate.evaluate()
