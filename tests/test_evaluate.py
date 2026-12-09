import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pytest

from noisy_rl import evaluate
from noisy_rl.faults import SENSORS, Observation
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
        (0, 25),
        (25, 50),
        (50, 75),
        (75, 100),
        (100, 150),
        (150, 200),
        (200, 300),
        (300, 400),
        (400, 500),
        (500, 600),
        (600, 700),
        (700, 800),
        (800, 900),
        (900, 1000),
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
