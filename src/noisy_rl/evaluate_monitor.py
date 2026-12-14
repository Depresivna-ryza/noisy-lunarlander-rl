import csv
import json
import os
from argparse import ArgumentParser
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from typing import cast

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from noisy_rl.agent import Agent, choose_action, load_agent, model_path
from noisy_rl.faults import SENSORS, Fault, Outcome, SensorFault, make_lander
from noisy_rl.monitor import Monitor, latest_monitor

MODEL: Path | None = None
MONITOR: Path | None = None
EPISODES = 20
SEED = 30_000
ONSET_RANGE = (0, 400)
GROWTH_RATE_SIGMA = 0.001
WORKERS = min(8, os.cpu_count() or 1)

_worker_monitor: Monitor | None = None
_worker_agent: Agent | None = None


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
    first_alarm: int | None
    detection_delay: int | None


def summarize_episode(traces: list[Trace], onset: int | None, outcome: Outcome) -> Episode:
    alarms = [row.step for row in traces if row.alarm]
    delay = next((step - onset for step in alarms if onset is not None and step >= onset), None)
    return Episode(
        traces[0].condition,
        traces[0].episode,
        traces[0].seed,
        traces[-1].step,
        outcome,
        onset,
        alarms[0] if alarms else None,
        delay,
    )


def is_valid_detection(episode: Episode) -> bool:
    """A detection is valid only if the first alarm happens after fault onset."""
    return (
        episode.detection_delay is not None
        and episode.first_alarm is not None
        and episode.onset is not None
        and episode.first_alarm >= episode.onset
    )


def metric_counts(episodes: list[Episode]) -> list[tuple[str, int, int]]:
    """Return (label, count, denominator); K-step counts are cumulative.

    Faulty episodes form three exclusive groups: a pre-onset (false) alarm,
    a valid post-onset detection, or no alarm at all. An episode that alarms
    before onset is not counted as a post-onset detection, even if the monitor
    alarms again later.
    """
    healthy = [row for row in episodes if row.onset is None]
    faulty = [row for row in episodes if row.onset is not None and row.length >= row.onset]
    healthy_alarms = sum(row.first_alarm is not None for row in healthy)
    before = sum(
        row.first_alarm is not None and row.onset is not None and row.first_alarm < row.onset
        for row in faulty
    )
    delays = [
        row.detection_delay
        for row in faulty
        if is_valid_detection(row) and row.detection_delay is not None
    ]
    no_alarm = sum(row.first_alarm is None for row in faulty)
    return [
        ("Healthy: alarm", healthy_alarms, len(healthy)),
        ("Healthy: no alarm", len(healthy) - healthy_alarms, len(healthy)),
        ("Faulty: alarm before onset", before, len(faulty)),
        *(
            (f"Faulty: detected within {k} steps", sum(delay <= k for delay in delays), len(faulty))
            for k in (50, 100, 200)
        ),
        ("Faulty: detected eventually (K = ∞)", len(delays), len(faulty)),
        ("Faulty: no alarm", no_alarm, len(faulty)),
    ]


def rollout(
    monitor: Monitor, agent: Agent, env: SensorFault, condition: str
) -> tuple[list[Trace], list[Episode]]:
    traces: list[Trace] = []
    episodes: list[Episode] = []
    try:
        for episode in range(EPISODES):
            seed = SEED + episode
            observation, info = env.reset(seed=seed)
            prediction = monitor.reset(observation)
            rows = [Trace(condition, episode, seed, 0, prediction.score, prediction.alarm)]
            terminated, truncated = False, False
            while not (terminated or truncated):
                action = choose_action(agent, observation)
                observation, _, terminated, truncated, info = env.step(action)
                prediction = monitor.step(action, observation)
                rows.append(
                    Trace(condition, episode, seed, len(rows), prediction.score, prediction.alarm)
                )
            # Outcome and onset are evaluator-only metadata; the monitor never receives them.
            outcome = cast(Outcome, info["outcome"])
            onset = None if env.mode == "healthy" else env.onset
            episodes.append(summarize_episode(rows, onset, outcome))
            traces.extend(rows)
    finally:
        env.close()
    print(f"Finished {condition}: {EPISODES} episodes", flush=True)
    return traces, episodes


def write_csv(path: Path, rows: Sequence[Trace | Episode]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=asdict(rows[0]))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


OUTCOME_STYLES = {
    "landed": ("Landed (rest)", "tab:green", "o"),
    "crash_or_outside": ("Crash / out of bounds", "tab:red", "x"),
    "timeout": ("Time limit", "tab:gray", "s"),
}


def score_figure(
    traces: list[Trace], episodes: list[Episode], threshold: float, max_step: int | None = None
) -> Figure:
    """One panel per episode; fault markers use episode-local action-step indices."""
    columns = min(4, len(episodes))
    rows = (len(episodes) + columns - 1) // columns
    if threshold <= 0:
        raise ValueError("Monitor threshold must be positive for logarithmic score plots.")
    x_max = max(1, max_step if max_step is not None else max(row.step for row in traces))
    figure = Figure(figsize=(4 * columns, 2.7 * rows), layout="constrained")
    for index, episode in enumerate(episodes):
        ax = figure.add_subplot(rows, columns, index + 1)
        selected = [row for row in traces if row.episode == episode.episode]
        scale_factor = max(
            2.0,
            max(
                (
                    max(row.score / threshold, threshold / row.score)
                    for row in selected
                    if row.score > 0
                ),
                default=1.0,
            )
            * 1.1,
        )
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
        if episode.first_alarm is not None:
            ax.axvline(  # pyright: ignore[reportUnknownMemberType]
                episode.first_alarm,
                color="tab:purple",
                linestyle="--",
                label="First monitor alarm",
            )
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
            xlim=(0, x_max),
        )
        ax.set(yscale="log")
        ax.set_ylim(threshold / scale_factor, threshold * scale_factor)
        if index == 0:
            ax.legend(fontsize=8)  # pyright: ignore[reportUnknownMemberType]
    figure.suptitle(  # pyright: ignore[reportUnknownMemberType]
        f"{episodes[0].condition}: sensor monitor scores\n"
        "Faults reset each episode; purple dashed line: first monitor alarm."
    )
    return figure


def summary_figure(cases: dict[str, list[Episode]]) -> Figure:
    columns = len(cases)
    figure = Figure(figsize=(max(15, 5 * columns), 5), layout="constrained")
    axes: list[Axes] = []
    colors = ["tab:red", "tab:green", "tab:orange", *["tab:blue"] * 4, "tab:gray"]
    for column, (case, episodes) in enumerate(cases.items()):
        counts = metric_counts(episodes)
        ax = figure.add_subplot(1, columns, column + 1, sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.barh(  # pyright: ignore[reportUnknownMemberType]
            [label for label, _, _ in counts],
            [100 * count / total if total else 0 for _, count, total in counts],
            color=colors,
        )
        for index, (_, count, total) in enumerate(counts):
            ax.text(  # pyright: ignore[reportUnknownMemberType]
                102,
                index,
                f"{count}/{total}" if total else "N/A",
                va="center",
                fontsize=9,
            )
        ax.set(
            title=case.replace("_", " ").capitalize(),
            xlabel="Episodes (%)",
            xlim=(0, 115),
            xticks=[0, 25, 50, 75, 100],
            ylim=(len(counts) - 0.5, -0.5),
        )
        if columns > 2 and column > 0:
            ax.tick_params(axis="y", labelleft=False)  # pyright: ignore[reportUnknownMemberType]
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "K is measured from fault onset; K-step bars are cumulative. "
        "A pre-onset alarm is a false positive and disqualifies the episode "
        "from post-onset detection.\n"
        "Fault metrics exclude episodes ending before onset. Counts are shown beside each bar.",
        fontsize=9,
    )
    return figure


def summary_sensor_figure(episodes: list[Episode]) -> Figure:
    figure = summary_figure(
        {
            sensor: [row for row in episodes if row.condition in ("healthy", sensor)]
            for sensor in SENSORS
        }
    )
    figure.suptitle("Frozen sensor: monitor detection metrics")  # pyright: ignore[reportUnknownMemberType]
    return figure


def delay_figure(cases: dict[str, list[Episode]]) -> Figure:
    delays = {
        case: [
            row.detection_delay
            for row in episodes
            if is_valid_detection(row) and row.detection_delay is not None
        ]
        for case, episodes in cases.items()
    }
    maximum = max((delay for values in delays.values() for delay in values), default=0)
    bins = list(range(0, maximum + 26, 25))
    figure = Figure(figsize=(12, 4), layout="constrained")
    axes: list[Axes] = []
    for column, (case, values) in enumerate(delays.items()):
        ax = figure.add_subplot(1, 2, column + 1, sharey=axes[0] if axes else None)
        ax.hist(values, bins=bins, color="tab:blue", edgecolor="white")  # pyright: ignore[reportUnknownMemberType]
        ax.set(
            title=f"{case.capitalize()} · detections: {len(values)}",
            xlabel="Steps from fault onset to first post-onset alarm",
            ylabel="Episodes",
            xlim=(0, bins[-1]),
        )
        axes.append(ax)
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "One delay per valid detected episode; missed episodes and pre-onset false alarms "
        "are excluded. Bin width: 25 steps.",
        fontsize=9,
    )
    return figure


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
        max_step = max(row.step for traces, _ in outcomes.values() for row in traces)
    _worker_monitor, _worker_agent = None, None
    folder.mkdir()
    healthy_traces, healthy_episodes = outcomes["healthy"]
    cases: dict[str, list[Episode]] = {}
    for case in ("noise", "failure"):
        traces = healthy_traces.copy()
        episodes = healthy_episodes.copy()
        conditions = ["noise"] if case == "noise" else list(SENSORS)
        for condition in conditions:
            new_traces, new_episodes = outcomes[condition]
            traces.extend(new_traces)
            episodes.extend(new_episodes)
        output = folder / case
        output.mkdir()
        write_csv(output / "scores.csv", traces)
        write_csv(output / "episodes.csv", episodes)
        for condition in dict.fromkeys(row.condition for row in episodes):
            figure = score_figure(
                [row for row in traces if row.condition == condition],
                [row for row in episodes if row.condition == condition],
                monitor.threshold,
                max_step,
            )
            figure.savefig(output / f"scores_{condition}.png", dpi=140)  # pyright: ignore[reportUnknownMemberType]
            plt.close(figure)
        cases[case] = episodes
    for name, figure in (
        ("summary", summary_figure(cases)),
        ("summary_sensor", summary_sensor_figure(cases["failure"])),
        ("delays", delay_figure(cases)),
    ):
        figure.savefig(folder / f"{name}.png", dpi=140)  # pyright: ignore[reportUnknownMemberType]
        plt.close(figure)
    settings = {
        "monitor": type(monitor).__name__,
        "threshold": monitor.threshold,
        "episodes_per_condition": EPISODES,
        "seed": SEED,
        "onset_range": ONSET_RANGE,
        "growth_rate_sigma": GROWTH_RATE_SIGMA,
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved evaluation and plots to {folder}")
    return folder


def evaluate_saved(path: Path | None = MODEL, monitor_path: Path | None = MONITOR) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    monitor_path = monitor_path or latest_monitor(path.parent)
    agent = load_agent(path)
    monitor = Monitor.load(monitor_path, agent)
    folder = monitor_path / f"evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}"
    return evaluate(monitor, agent, folder)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "monitor", nargs="?", type=Path, default=MONITOR, help="Saved monitor folder"
    )
    args = parser.parse_args()
    evaluate_saved(monitor_path=args.monitor)


if __name__ == "__main__":
    main()
