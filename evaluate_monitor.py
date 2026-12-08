"""Evaluate monitors through their observation/action interface and plot alarms.

Noise and frozen-sensor experiments have separate outputs, sharing a healthy baseline.
Fault metadata is used only for evaluation, never passed to the monitor.
"""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from typing import Literal

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from agent import Agent, choose_action, load_agent, model_path
from faults import SENSORS, Fault, SensorFault, make_lander
from mahalanobis import MahalanobisMonitor
from monitor import Monitor

MODEL: Path | None = None
MONITOR: Path | None = None
EPISODES = 20
SEED = 30_000
ONSET_RANGE = (0, 400)
GROWTH_RATE_SIGMA = 0.001
WORKERS = min(8, os.cpu_count() or 1)

_worker_monitor: Monitor | None = None
_worker_agent: Agent | None = None

type Outcome = Literal["landed", "crash_or_outside", "timeout"]
OUTCOME_STYLES = {
    "landed": ("Landed (rest)", "tab:green", "o"),
    "crash_or_outside": ("Crash / out of bounds", "tab:red", "x"),
    "timeout": ("Time limit", "tab:gray", "s"),
}


@dataclass(frozen=True)
class Trace:
    condition: str
    episode: int
    seed: int
    step: int
    score: float
    alarm: bool


@dataclass(frozen=True)
class Episode:
    condition: str
    episode: int
    seed: int
    length: int
    outcome: Outcome
    onset: int | None
    sensor: int | None
    first_alarm: int | None
    first_detection: int | None
    detection_delay: int | None
    healthy_steps: int
    false_alarm_steps: int
    alarm_steps: int


@dataclass(frozen=True)
class Summary:
    condition: str
    episodes: int
    healthy_steps: int
    false_alarm_steps: int
    false_alarm_step_rate: float
    episodes_with_false_alarms: int
    exposed_episodes: int
    detected_episodes: int
    detection_rate: float | None
    mean_detection_delay: float | None


def summarize_episode(
    traces: list[Trace], onset: int | None, sensor: int | None, outcome: Outcome
) -> Episode:
    alarms = [row.step for row in traces if row.alarm]
    detections = [step for step in alarms if onset is not None and step >= onset]
    healthy = [row for row in traces if onset is None or row.step < onset]
    first_detection = detections[0] if detections else None
    return Episode(
        condition=traces[0].condition,
        episode=traces[0].episode,
        seed=traces[0].seed,
        length=traces[-1].step,
        outcome=outcome,
        onset=onset,
        sensor=sensor,
        first_alarm=alarms[0] if alarms else None,
        first_detection=first_detection,
        detection_delay=(
            first_detection - onset if first_detection is not None and onset is not None else None
        ),
        healthy_steps=len(healthy),
        false_alarm_steps=sum(row.alarm for row in healthy),
        alarm_steps=len(alarms),
    )


def rollout(
    monitor: Monitor, agent: Agent, env: SensorFault, condition: str
) -> tuple[list[Trace], list[Episode]]:
    traces: list[Trace] = []
    episodes: list[Episode] = []
    try:
        for episode in range(EPISODES):
            seed = SEED + episode
            observation, _ = env.reset(seed=seed)
            prediction = monitor.reset(observation)
            rows = [Trace(condition, episode, seed, 0, prediction.score, prediction.alarm)]
            terminated, truncated = False, False
            reward = 0.0
            step = 0
            while not (terminated or truncated):
                action = choose_action(agent, observation)
                observation, reward, terminated, truncated, _ = env.step(action)
                prediction = monitor.step(action, observation)
                step += 1
                rows.append(
                    Trace(condition, episode, seed, step, prediction.score, prediction.alarm)
                )
            onset = None if env.mode == "healthy" else env.onset
            sensor = env.sensor if env.mode == "failure" else None
            # Match evaluate.py: terminal +100 means rest, not necessarily on the pad.
            outcome: Outcome = "timeout"
            if terminated:
                outcome = "landed" if reward == 100 else "crash_or_outside"
            episodes.append(summarize_episode(rows, onset, sensor, outcome))
            traces.extend(rows)
    finally:
        env.close()
    print(f"Finished {condition}: {EPISODES} episodes", flush=True)
    return traces, episodes


def summarize(episodes: list[Episode]) -> list[Summary]:
    summaries: list[Summary] = []
    for condition in dict.fromkeys(row.condition for row in episodes):
        rows = [row for row in episodes if row.condition == condition]
        healthy_steps = sum(row.healthy_steps for row in rows)
        false_alarms = sum(row.false_alarm_steps for row in rows)
        exposed = sum(row.onset is not None and row.length >= row.onset for row in rows)
        delays = [row.detection_delay for row in rows if row.detection_delay is not None]
        summaries.append(
            Summary(
                condition,
                len(rows),
                healthy_steps,
                false_alarms,
                false_alarms / healthy_steps if healthy_steps else 0.0,
                sum(row.false_alarm_steps > 0 for row in rows),
                exposed,
                len(delays),
                len(delays) / exposed if exposed else None,
                mean(delays) if delays else None,
            )
        )
    return summaries


def write_csv(path: Path, rows: list[Trace] | list[Episode] | list[Summary]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=asdict(rows[0]))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def score_figure(traces: list[Trace], episodes: list[Episode], threshold: float) -> Figure:
    """One panel per episode; fault markers use episode-local action-step indices."""
    columns = min(4, len(episodes))
    rows = (len(episodes) + columns - 1) // columns
    figure = Figure(figsize=(4 * columns, 2.7 * rows), layout="constrained")
    for index, episode in enumerate(episodes):
        ax = figure.add_subplot(rows, columns, index + 1)
        selected = [row for row in traces if row.episode == episode.episode]
        ax.plot(  # pyright: ignore[reportUnknownMemberType]
            [row.step for row in selected],
            [row.score for row in selected],
            color="tab:blue",
            linewidth=0.8,
            label="Alarm score",
        )
        ax.axhline(  # pyright: ignore[reportUnknownMemberType]
            threshold,
            color="tab:red",
            linestyle="--",
            label="Threshold",
        )
        if episode.onset is not None:
            ax.axvline(  # pyright: ignore[reportUnknownMemberType]
                episode.onset,
                color="tab:orange",
                linestyle=":",
                label="Fault onset",
            )
            if episode.onset <= episode.length:
                ax.axvspan(episode.onset, episode.length, color="tab:orange", alpha=0.08)  # pyright: ignore[reportUnknownMemberType]
        label, color, marker = OUTCOME_STYLES[episode.outcome]
        ax.axvline(episode.length, color=color, alpha=0.7, label=label)  # pyright: ignore[reportUnknownMemberType]
        ax.plot(  # pyright: ignore[reportUnknownMemberType]
            [episode.length],
            [selected[-1].score],
            color=color,
            marker=marker,
            markersize=6,
        )
        ax.set(
            title=(
                f"Episode {episode.episode + 1} · seed {episode.seed}\n"
                f"{label} at step {episode.length}"
            ),
            xlabel="Episode step",
            ylabel="Alarm score",
            ylim=(0, None),
        )
        if index == 0:
            ax.legend(fontsize=8)  # pyright: ignore[reportUnknownMemberType]
    figure.suptitle(  # pyright: ignore[reportUnknownMemberType]
        f"{episodes[0].condition}: observation-only monitor scores\n"
        "Faults reset each episode; a score above the threshold raises an alarm."
    )
    return figure


def summary_figure(summaries: list[Summary]) -> Figure:
    figure = Figure(figsize=(12, 4), layout="constrained")
    ax = figure.add_subplot(1, 2, 1)
    ax.bar(  # pyright: ignore[reportUnknownMemberType]
        [row.condition for row in summaries],
        [100 * row.false_alarm_step_rate for row in summaries],
        color="tab:blue",
    )
    ax.set(title="False alarms on healthy observations", ylabel="Alarmed healthy steps (%)")
    ax.tick_params(axis="x", labelrotation=35)  # pyright: ignore[reportUnknownMemberType]
    ax = figure.add_subplot(1, 2, 2)
    faults = [row for row in summaries if row.detection_rate is not None]
    ax.bar(  # pyright: ignore[reportUnknownMemberType]
        [row.condition for row in faults],
        [100 * row.detected_episodes / row.exposed_episodes for row in faults],
        color="tab:orange",
    )
    ax.set(
        title="Any alarm at or after fault onset",
        ylabel="Exposed episodes detected (%)",
        ylim=(0, 100),
    )
    ax.tick_params(axis="x", labelrotation=35)  # pyright: ignore[reportUnknownMemberType]
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "Healthy steps include pre-onset observations. Episodes ending before onset are excluded.\n"
        "Alarms are not latched: post-onset detections can follow pre-onset false alarms.",
        fontsize=9,
    )
    return figure


def save_results(
    folder: Path, traces: list[Trace], episodes: list[Episode], threshold: float
) -> None:
    folder.mkdir()
    summaries = summarize(episodes)
    write_csv(folder / "scores.csv", traces)
    write_csv(folder / "episodes.csv", episodes)
    write_csv(folder / "summary.csv", summaries)
    figure = summary_figure(summaries)
    figure.savefig(folder / "summary.png", dpi=140)  # pyright: ignore[reportUnknownMemberType]
    plt.close(figure)
    for condition in dict.fromkeys(row.condition for row in episodes):
        figure = score_figure(
            [row for row in traces if row.condition == condition],
            [row for row in episodes if row.condition == condition],
            threshold,
        )
        figure.savefig(folder / f"scores_{condition}.png", dpi=140)  # pyright: ignore[reportUnknownMemberType]
        plt.close(figure)


def _condition(
    specification: tuple[str, Fault, int | None],
) -> tuple[str, list[Trace], list[Episode]]:
    monitor = _worker_monitor
    agent = _worker_agent
    if monitor is None or agent is None:
        raise RuntimeError("evaluation worker has no monitor.")
    condition, mode, sensor = specification
    env = SensorFault(
        make_lander(),
        mode,
        onset_range=ONSET_RANGE,
        growth_rate=GROWTH_RATE_SIGMA,
        sensor=sensor,
    )
    traces, episodes = rollout(monitor, agent, env, condition)
    return condition, traces, episodes


def evaluate(monitor: Monitor, agent: Agent, folder: Path) -> Path:
    """Shared evaluator; each condition runs in its own worker process."""
    global _worker_monitor, _worker_agent
    _worker_monitor, _worker_agent = monitor, agent
    specifications: list[tuple[str, Fault, int | None]] = [
        ("healthy", "healthy", None),
        ("noise", "noise", None),
        *((name, "failure", sensor) for sensor, name in enumerate(SENSORS)),
    ]
    with ProcessPoolExecutor(
        max_workers=min(WORKERS, len(specifications)),
        mp_context=get_context("fork"),
    ) as pool:
        outcomes = {
            condition: (traces, episodes)
            for condition, traces, episodes in pool.map(_condition, specifications)
        }
    _worker_monitor, _worker_agent = None, None
    folder.mkdir()
    healthy_traces, healthy_episodes = outcomes["healthy"]
    noise_traces, noise_episodes = outcomes["noise"]
    save_results(
        folder / "noise",
        healthy_traces + noise_traces,
        healthy_episodes + noise_episodes,
        monitor.threshold,
    )
    failure_traces: list[Trace] = []
    failure_episodes: list[Episode] = []
    for name in SENSORS:
        traces, episodes = outcomes[name]
        failure_traces.extend(traces)
        failure_episodes.extend(episodes)
    save_results(
        folder / "failure",
        healthy_traces + failure_traces,
        healthy_episodes + failure_episodes,
        monitor.threshold,
    )
    settings = {
        "monitor": type(monitor).__name__,
        "threshold": monitor.threshold,
        "episodes_per_condition": EPISODES,
        "seed": SEED,
        "onset_range": ONSET_RANGE,
        "growth_rate_sigma": GROWTH_RATE_SIGMA,
        "fault_reset": "every episode",
        "alarm": "score > threshold; not latched",
        "scored_observations": "initial, intermediate, and terminal observations",
        "detection": "first alarm at or after onset; pre-onset alarms reported separately",
        "outcomes": (
            "terminal +100: landed/rest; other termination: crash/outside; truncation: timeout"
        ),
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved evaluation and plots to {folder}")
    return folder


def evaluate_saved(path: Path | None = MODEL, monitor_path: Path | None = MONITOR) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    if monitor_path is None:
        monitor_path = sorted(path.parent.glob("monitor-*/monitor.npz"))[-1]
    monitor = MahalanobisMonitor.load(monitor_path)
    folder = monitor_path.parent / f"evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}"
    return evaluate(monitor, load_agent(path), folder)


if __name__ == "__main__":
    evaluate_saved()
