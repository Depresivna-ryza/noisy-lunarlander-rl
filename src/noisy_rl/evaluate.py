"""Evaluate one saved agent on episode-local sensor-fault experiments."""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from itertools import pairwise
from math import log10
from multiprocessing import get_context
from pathlib import Path
from random import Random
from statistics import mean, stdev
from typing import cast

import torch

from noisy_rl.agent import Agent, choose_action, load_agent, model_path
from noisy_rl.faults import SENSORS, Fault, Outcome, SensorFault, make_lander, summarize_outcomes

MODEL: Path | None = None
SEED = 1000
EPISODES = 100  # Same environment/fault seeds for every condition.
WORKERS = min(8, os.cpu_count() or 1)
GROWTH_RATES = (0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)
NOISE_LEVELS = (0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.45, 0.6)
ONSET_RANGES = ((0, 0), (0, 100), (100, 300), (300, 600), (600, 1000))
GROWTH_RATE = 0.001  # Held constant in the noise onset sweep.
PINK_NOISE = False  # True for pink noise, False for white noise in the noise onset sweep.
FIXED_ONSET = (100, 100)
FIXED_ONSET_GROWTH_SAMPLES = 30
FIXED_ONSET_GROWTH_BOUNDS = (0.00001, 0.1)
HEATMAP_ONSET_THRESHOLDS = (0, 50, 100, 150, 200, 300, 400, 500, 1000)
HEATMAP_ONSET_RANGES = tuple(pairwise(HEATMAP_ONSET_THRESHOLDS))


def sample_growth_rates() -> list[float]:
    """Sample reproducible log-uniform rates so each order of magnitude is represented."""
    rng = Random(SEED)
    low, high = (log10(value) for value in FIXED_ONSET_GROWTH_BOUNDS)
    return sorted(10 ** rng.uniform(low, high) for _ in range(FIXED_ONSET_GROWTH_SAMPLES))


@dataclass
class Episode:
    experiment: str
    condition: str
    episode: int
    seed: int
    return_: float
    length: int
    outcome: Outcome
    onset_low: int
    onset_high: int
    onset: int
    sensor: int
    frozen_value: float | None
    growth_rate: float
    fixed_sigma: float | None
    pink_noise: bool
    sigma_end: float


@dataclass(frozen=True)
class Condition:
    experiment: str
    name: str
    mode: Fault
    onset_range: tuple[int, int] = (0, 1000)
    growth_rate: float = 0.00001
    fixed_sigma: float | None = None
    sensor: int | None = None
    pink_noise: bool = False


_worker_agent: Agent | None = None


def rollout(
    agent: Agent,
    env: SensorFault,
    experiment: str,
    condition: str,
    episodes: int,
    seed_start: int | None = None,
) -> list[Episode]:
    rows: list[Episode] = []
    try:
        for episode in range(episodes):
            seed = (SEED if seed_start is None else seed_start) + episode
            observation, info = env.reset(seed=seed)
            total, length = 0.0, 0
            terminated, truncated = False, False
            reward = 0.0
            while not (terminated or truncated):
                observation, reward, terminated, truncated, info = env.step(
                    choose_action(agent, observation)
                )
                total += reward
                length += 1
            outcome = cast(Outcome, info["outcome"])
            rows.append(
                Episode(
                    experiment=experiment,
                    condition=condition,
                    episode=episode,
                    seed=seed,
                    return_=total,
                    length=length,
                    outcome=outcome,
                    onset_low=env.onset_range[0],
                    onset_high=env.onset_range[1],
                    onset=env.onset,
                    sensor=env.sensor if env.mode == "failure" else -1,
                    frozen_value=env.frozen_value,
                    growth_rate=env.growth_rate if env.mode == "noise" else 0.0,
                    fixed_sigma=env.fixed_sigma,
                    pink_noise=env.pink_noise,
                    sigma_end=env.sigma,
                )
            )
    finally:
        env.close()
    print(f"Finished {experiment}: {condition}", flush=True)
    return rows


def report(condition: str, rows: list[Episode]) -> None:
    returns = [row.return_ for row in rows]
    outcomes = summarize_outcomes(row.outcome for row in rows)
    print(
        f"{condition}: return {mean(returns):.1f} +/- "
        f"{stdev(returns) if len(returns) > 1 else 0:.1f}; "
        f"score >=200: {sum(r >= 200 for r in returns)}/{len(rows)}; "
        f"landed: {outcomes.landed}/{len(rows)} ({outcomes.landing_rate:.1%}); "
        f"crash/outside: {outcomes.crashed}/{len(rows)}; timeout: {outcomes.timed_out}/{len(rows)}",
        flush=True,
    )


def conditions(sampled_rates: list[float]) -> list[Condition]:
    specifications = [Condition("healthy", "healthy", "healthy")]
    for rate in sampled_rates:
        specifications.append(
            Condition(
                "noise_growth_fixed_onset",
                f"growth_{rate}",
                "noise",
                onset_range=FIXED_ONSET,
                growth_rate=rate,
                pink_noise=PINK_NOISE,
            )
        )
    heatmap_conditions: list[tuple[Fault, int | None, str]] = [
        ("healthy", None, "healthy"),
        ("noise", None, "noise"),
        *[("failure", sensor, name) for sensor, name in enumerate(SENSORS)],
    ]
    for onset in HEATMAP_ONSET_RANGES:
        for mode, sensor, name in heatmap_conditions:
            specifications.append(
                Condition(
                    "fault_onset_heatmap",
                    f"{name}_onset_{onset[0]}_{onset[1]}",
                    mode,
                    onset_range=onset,
                    sensor=sensor,
                    growth_rate=GROWTH_RATE,
                    pink_noise=PINK_NOISE if mode == "noise" else False,
                )
            )
    for rate in GROWTH_RATES:
        specifications.append(
            Condition(
                "noise_growth",
                f"growth_{rate}",
                "noise",
                onset_range=(0, 400),
                growth_rate=rate,
                pink_noise=PINK_NOISE,
            )
        )
    for sigma in NOISE_LEVELS:
        specifications.append(
            Condition(
                "noise_fixed",
                f"sigma_{sigma}",
                "noise",
                onset_range=(0, 400),
                fixed_sigma=sigma,
                pink_noise=PINK_NOISE,
            )
        )
    for sensor, name in enumerate(SENSORS):
        specifications.append(
            Condition(
                "failure_sensor",
                name,
                "failure",
                onset_range=(0, 400),
                sensor=sensor,
            )
        )
    modes: tuple[Fault, ...] = ("noise", "failure")
    for mode in modes:
        for onset in ONSET_RANGES:
            specifications.append(
                Condition(
                    f"{mode}_onset",
                    f"onset_{onset[0]}_{onset[1]}",
                    mode,
                    onset_range=onset,
                    growth_rate=GROWTH_RATE,
                    pink_noise=PINK_NOISE if mode == "noise" else False,
                )
            )
    return specifications


def run_condition(
    agent: Agent, specification: Condition, episodes: int, seed: int
) -> list[Episode]:
    env = SensorFault(
        make_lander(),
        specification.mode,
        onset_range=specification.onset_range,
        growth_rate=specification.growth_rate,
        fixed_sigma=specification.fixed_sigma,
        sensor=specification.sensor,
        pink_noise=specification.pink_noise,
    )
    return rollout(agent, env, specification.experiment, specification.name, episodes, seed)


def initialize_worker(path: Path) -> None:
    global _worker_agent
    # Spawn fresh processes instead of inheriting PyTorch's thread state via fork.
    torch.set_num_threads(1)
    _worker_agent = load_agent(path)


def worker_condition(specification: Condition, episodes: int, seed: int) -> list[Episode]:
    if _worker_agent is None:
        raise RuntimeError("Evaluation worker has no agent")
    return run_condition(_worker_agent, specification, episodes, seed)


def evaluate(path: Path | None = MODEL) -> Path:
    if WORKERS < 1 or EPISODES < 1:
        raise ValueError("WORKERS and EPISODES must be positive")
    path = model_path(path)
    sampled_rates = sample_growth_rates()
    specifications = conditions(sampled_rates)
    workers = min(WORKERS, len(specifications))
    folder = path.parent / f"evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    print(f"Evaluating {len(specifications)} conditions with {workers} worker(s)", flush=True)
    if workers == 1:
        torch.set_num_threads(1)
        agent = load_agent(path)
        rows = [
            row
            for specification in specifications
            for row in run_condition(agent, specification, EPISODES, SEED)
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=initialize_worker,
            initargs=(path.resolve(),),
        ) as pool:
            # map keeps CSV ordering stable even when workers finish out of order.
            rows = [
                row
                for group in pool.map(
                    partial(worker_condition, episodes=EPISODES, seed=SEED),
                    specifications,
                )
                for row in group
            ]
    output = folder / "episodes.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    settings = {
        "model": str(path.resolve()),
        "seed": SEED,
        "episodes": EPISODES,
        "workers": workers,
        "growth_rates": GROWTH_RATES,
        "noise_levels": NOISE_LEVELS,
        "onset_ranges": ONSET_RANGES,
        "onset_noise_growth_rate": GROWTH_RATE,
        "pink_noise": PINK_NOISE,
        "fixed_onset": FIXED_ONSET,
        "fixed_onset_growth_bounds": FIXED_ONSET_GROWTH_BOUNDS,
        "fixed_onset_growth_sampling": "log-uniform",
        "fixed_onset_growth_rates": sampled_rates,
        "heatmap_onset_ranges": HEATMAP_ONSET_RANGES,
        "heatmap_noise_growth_rate": GROWTH_RATE,
        "fault_reset": "every episode; onset and unforced sensor resampled",
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for experiment, condition in dict.fromkeys((row.experiment, row.condition) for row in rows):
        report(
            f"{experiment}/{condition}",
            [row for row in rows if (row.experiment, row.condition) == (experiment, condition)],
        )
    print(f"Saved {output}")
    return output


def main() -> None:
    evaluate()


if __name__ == "__main__":
    main()
