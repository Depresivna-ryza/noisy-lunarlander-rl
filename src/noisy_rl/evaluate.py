"""Evaluate one saved agent on six episode-local sensor-fault experiments."""

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import torch

from noisy_rl.agent import Agent, choose_action, load_agent, model_path
from noisy_rl.faults import SENSORS, SensorFault, make_lander

MODEL: Path | None = None
SEED = 1000
EPISODES = 20  # Same environment/fault seeds for every condition.
GROWTH_RATES = (0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)
NOISE_LEVELS = (0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.45, 0.6)
ONSET_RANGES = ((0, 0), (0, 100), (100, 300), (300, 600), (600, 1000))
GROWTH_RATE = 0.0003  # Held constant in the noise onset sweep.
PINK_NOISE = False  # True for pink noise, False for white noise in the noise onset sweep.


@dataclass
class Episode:
    experiment: str
    condition: str
    episode: int
    seed: int
    return_: float
    length: int
    outcome: str
    onset_low: int
    onset_high: int
    onset: int
    sensor: int
    frozen_value: float | None
    growth_rate: float
    fixed_sigma: float | None
    pink_noise: bool
    sigma_end: float


def rollout(
    agent: Agent,
    env: SensorFault,
    experiment: str,
    condition: str,
    episodes: int,
) -> list[Episode]:
    rows: list[Episode] = []
    try:
        for episode in range(episodes):
            seed = SEED + episode
            observation, _ = env.reset(seed=seed)
            total, length = 0.0, 0
            terminated, truncated = False, False
            reward = 0.0
            while not (terminated or truncated):
                observation, reward, terminated, truncated, _ = env.step(
                    choose_action(agent, observation)
                )
                total += reward
                length += 1
            # Rest is a landing proxy, not proof of landing on the pad.
            outcome = "rest" if terminated and reward == 100 else "crash_or_outside"
            if truncated and not terminated:
                outcome = "timeout"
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
    print(
        f"{condition}: return {mean(returns):.1f} +/- "
        f"{stdev(returns) if len(returns) > 1 else 0:.1f}; "
        f"score >=200: {sum(r >= 200 for r in returns)}/{len(rows)}; "
        f"rest: {sum(r.outcome == 'rest' for r in rows)}/{len(rows)}",
        flush=True,
    )


def evaluate(path: Path | None = MODEL) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    agent = load_agent(path)
    folder = path.parent / f"evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    rows = rollout(agent, SensorFault(make_lander(), "healthy"), "healthy", "healthy", EPISODES)
    for rate in GROWTH_RATES:
        rows += rollout(
            agent,
            SensorFault(
                make_lander(),
                "noise",
                onset_range=(0, 400),
                growth_rate=rate,
                pink_noise=PINK_NOISE,
            ),
            "noise_growth",
            f"growth_{rate}",
            EPISODES,
        )
    for sigma in NOISE_LEVELS:
        rows += rollout(
            agent,
            SensorFault(
                make_lander(),
                "noise",
                onset_range=(0, 400),
                fixed_sigma=sigma,
                pink_noise=PINK_NOISE,
            ),
            "noise_fixed",
            f"sigma_{sigma}",
            EPISODES,
        )
    for sensor, name in enumerate(SENSORS):
        rows += rollout(
            agent,
            SensorFault(make_lander(), "failure", onset_range=(0, 400), sensor=sensor),
            "failure_sensor",
            name,
            EPISODES,
        )
    for mode in ("noise", "failure"):
        for onset in ONSET_RANGES:
            rows += rollout(
                agent,
                SensorFault(
                    make_lander(),
                    mode,
                    onset_range=onset,
                    growth_rate=GROWTH_RATE,
                    pink_noise=PINK_NOISE if mode == "noise" else False,
                ),
                f"{mode}_onset",
                f"onset_{onset[0]}_{onset[1]}",
                EPISODES,
            )
    output = folder / "episodes.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    settings = {
        "model": str(path.resolve()),
        "seed": SEED,
        "episodes": EPISODES,
        "growth_rates": GROWTH_RATES,
        "noise_levels": NOISE_LEVELS,
        "onset_ranges": ONSET_RANGES,
        "onset_noise_growth_rate": GROWTH_RATE,
        "pink_noise": PINK_NOISE,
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
