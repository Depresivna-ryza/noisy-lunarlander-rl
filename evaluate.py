"""Healthy evaluation, controlled fault comparisons, and persistent degradation runs."""

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import torch

from agent import Agent, choose_action, load_agent, model_path
from faults import SENSORS, SensorFault, make_lander

MODEL: Path | None = None  # None loads the latest timestamped agent.
RUN_FAULTS = True  # Inspect healthy performance first; enable manually afterward.
SEED = 1000
EPISODES = 10
NOISE_LEVELS = (0.01, 0.03, 0.06, 0.1, 0.2)
FAILURE_TRIALS = 3
FAILURE_EPISODES = 5
PROGRESSIVE_EPISODES = 20
ONSET_RANGE = (100, 1000)  # Global action steps; sampled once per wrapper.
GROWTH_RATE = 0.00001  # Tune after looking at the noise sweep.


@dataclass
class Episode:
    condition: str
    trial: int
    episode: int
    seed: int
    return_: float
    length: int
    outcome: str
    start_step: int
    end_step: int
    onset: int
    sensor: int
    frozen_value: float | None
    sigma_start: float
    sigma_end: float


def rollout(
    agent: Agent,
    env: SensorFault,
    condition: str,
    episodes: int,
    trial: int = 0,
) -> list[Episode]:
    rows: list[Episode] = []
    for episode in range(episodes):
        seed = SEED + trial * 100 + episode
        observation, _ = env.reset(seed=seed)
        start, sigma_start = env.steps, env.sigma
        total, length = 0.0, 0
        terminated, truncated = False, False
        reward = 0.0
        while not (terminated or truncated):
            observation, reward, terminated, truncated, _ = env.step(
                choose_action(agent, observation)
            )
            total += reward
            length += 1
        # LunarLander v3 replaces the final reward with +/-100 on termination.
        # Rest is a landing proxy, not proof of landing on the pad.
        outcome = "rest" if terminated and reward == 100 else "crash_or_outside"
        if truncated and not terminated:
            outcome = "timeout"
        rows.append(
            Episode(
                condition,
                trial,
                episode,
                seed,
                total,
                length,
                outcome,
                start,
                env.steps,
                env.onset,
                env.sensor if env.mode == "failure" else -1,
                env.frozen_value,
                sigma_start,
                env.sigma,
            )
        )
    env.close()
    print(f"Finished {condition}, trial {trial + 1}", flush=True)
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
    # Tiny, one-observation inference batches are faster on CPU. Training uses CUDA.
    agent = load_agent(path)
    folder = path.parent / f"evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    rows = rollout(agent, SensorFault(make_lander(), "healthy"), "healthy", EPISODES)
    if RUN_FAULTS:
        for sigma in NOISE_LEVELS:
            rows += rollout(
                agent,
                SensorFault(
                    make_lander(), "noise", seed=SEED, onset_range=(0, 0), fixed_sigma=sigma
                ),
                f"noise_{sigma}",
                EPISODES,
            )
        for sensor, name in enumerate(SENSORS):
            for trial in range(FAILURE_TRIALS):
                rows += rollout(
                    agent,
                    SensorFault(
                        make_lander(),
                        "failure",
                        seed=SEED + trial,
                        onset_range=ONSET_RANGE,
                        sensor=sensor,
                    ),
                    f"failure_{name}",
                    FAILURE_EPISODES,
                    trial,
                )
        for mode in ("noise", "failure"):
            rows += rollout(
                agent,
                SensorFault(
                    make_lander(), mode, seed=SEED, onset_range=ONSET_RANGE, growth_rate=GROWTH_RATE
                ),
                f"progressive_{mode}",
                PROGRESSIVE_EPISODES,
            )
    output = folder / "episodes.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    settings = {
        "model": str(path.resolve()),
        "seed": SEED,
        "run_faults": RUN_FAULTS,
        "episodes": EPISODES,
        "noise_levels": NOISE_LEVELS,
        "failure_trials": FAILURE_TRIALS,
        "failure_episodes": FAILURE_EPISODES,
        "progressive_episodes": PROGRESSIVE_EPISODES,
        "onset_range": ONSET_RANGE,
        "growth_rate": GROWTH_RATE,
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for condition in dict.fromkeys(row.condition for row in rows):
        report(condition, [row for row in rows if row.condition == condition])
    print(f"Saved {output}")
    return output


if __name__ == "__main__":
    evaluate()
