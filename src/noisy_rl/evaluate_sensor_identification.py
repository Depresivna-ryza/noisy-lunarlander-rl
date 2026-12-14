import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from noisy_rl.agent import Agent, choose_action, load_agent, model_path
from noisy_rl.faults import SENSORS, SensorFault, make_lander
from noisy_rl.monitor import Monitor, latest_monitor
from noisy_rl.monitors.predictor import PredictorMonitor
from noisy_rl.trajectories import Trajectory

MODEL: Path | None = None
MONITOR: Path | None = None
EPISODES = 20  # Per frozen sensor; the same seeds are used for each sensor.
SEED = 50_000
ONSET = 100


@dataclass(frozen=True)
class Episode:
    sensor: str
    episode: int
    seed: int
    last_step: int
    predicted_sensor: str | None
    first_alarm: int | None
    pre_onset_alarm: bool


@dataclass(frozen=True)
class SensorAccuracy:
    sensor: str
    support: int
    correct: int
    accuracy: float | None


@dataclass(frozen=True)
class Classification:
    accuracy: float | None
    confusion_matrix: list[list[int]]  # True sensors by predicted sensors.
    per_sensor: list[SensorAccuracy]


def identify(monitor: PredictorMonitor, trajectory: Trajectory) -> str:
    """Identify the sensor at an alarm using only the history available at that alarm."""
    errors = monitor.feature_scores(*monitor.windows([trajectory]))
    # Match the alarm's rolling window; only the six continuous sensors can freeze.
    evidence = errors[-monitor.config.score_window :, : len(SENSORS)].mean(dim=0)
    return SENSORS[int(evidence.argmax().item())]


def rollout(monitor: PredictorMonitor, agent: Agent, sensor: int) -> list[Episode]:
    episodes: list[Episode] = []
    env = SensorFault(make_lander(), "failure", onset_range=(ONSET, ONSET), sensor=sensor)
    try:
        for episode in range(EPISODES):
            seed = SEED + episode
            observation, _ = env.reset(seed=seed)
            monitor.reset(observation)
            observations = [torch.tensor(observation)]
            actions: list[int] = []
            first_alarm = None
            predicted_sensor = None
            pre_onset_alarm = False
            done = False
            while not done:
                action = choose_action(agent, observation)
                observation, _, terminated, truncated, _ = env.step(action)
                actions.append(action)
                observations.append(torch.tensor(observation))
                prediction = monitor.step(action, observation)
                step = len(actions)
                if prediction.alarm:
                    if step < ONSET:
                        # A pre-onset alarm is a false positive; it disqualifies
                        # later alarms in the same episode from detection.
                        pre_onset_alarm = True
                        first_alarm = None
                        predicted_sensor = None
                    elif not pre_onset_alarm and first_alarm is None:
                        first_alarm = step
                        trajectory = (
                            torch.stack(observations),
                            torch.tensor(actions, dtype=torch.long),
                        )
                        predicted_sensor = identify(monitor, trajectory)
                done = terminated or truncated
            episodes.append(
                Episode(
                    SENSORS[sensor],
                    episode,
                    seed,
                    len(actions),
                    predicted_sensor,
                    first_alarm,
                    pre_onset_alarm,
                )
            )
    finally:
        env.close()
    print(f"Finished {SENSORS[sensor]}: {EPISODES} episodes", flush=True)
    return episodes


def classification_metrics(episodes: list[Episode]) -> Classification:
    """Accuracy conditional on detection, using one sensor prediction per episode."""
    count = len(SENSORS)
    matrix = [[0] * count for _ in SENSORS]
    for episode in episodes:
        if (
            episode.pre_onset_alarm
            or episode.first_alarm is None
            or episode.predicted_sensor is None
        ):
            continue
        matrix[SENSORS.index(episode.sensor)][SENSORS.index(episode.predicted_sensor)] += 1
    per_sensor = [
        SensorAccuracy(
            sensor,
            sum(matrix[i]),
            matrix[i][i],
            matrix[i][i] / sum(matrix[i]) if sum(matrix[i]) else None,
        )
        for i, sensor in enumerate(SENSORS)
    ]
    total = sum(row.support for row in per_sensor)
    return Classification(
        sum(row.correct for row in per_sensor) / total if total else None,
        matrix,
        per_sensor,
    )


def percentage(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "N/A"


def confusion_plot(ax: Axes, report: Classification) -> None:
    counts = report.confusion_matrix
    fractions = [[value / sum(row) if sum(row) else 0.0 for value in row] for row in counts]
    ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")  # pyright: ignore[reportUnknownMemberType]
    ax.set_xticks(range(len(SENSORS)), SENSORS, rotation=35, ha="right")  # pyright: ignore[reportUnknownMemberType]
    ax.set_yticks(range(len(SENSORS)), SENSORS)  # pyright: ignore[reportUnknownMemberType]
    for row, values in enumerate(counts):
        for column, value in enumerate(values):
            label = f"{value}\n{fractions[row][column]:.0%}" if sum(values) else "0\nN/A"
            ax.text(  # pyright: ignore[reportUnknownMemberType]
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if fractions[row][column] > 0.5 else "black",
            )
    ax.set(
        title=f"Confusion matrix · accuracy {percentage(report.accuracy)}",
        xlabel="Predicted sensor",
        ylabel="True frozen sensor",
    )


def report_figure(episodes: list[Episode]) -> Figure:
    report = classification_metrics(episodes)
    detected = sum(row.support for row in report.per_sensor)
    figure = Figure(figsize=(14, 6), layout="constrained")
    confusion_plot(figure.add_subplot(1, 2, 1), report)
    ax = figure.add_subplot(1, 2, 2)
    ax.bar(  # pyright: ignore[reportUnknownMemberType]
        range(len(SENSORS)),
        [row.accuracy or 0.0 for row in report.per_sensor],
        color=["tab:blue" if row.support else "lightgray" for row in report.per_sensor],
    )
    for i, row in enumerate(report.per_sensor):
        ax.text(  # pyright: ignore[reportUnknownMemberType]
            i,
            (row.accuracy or 0.0) + 0.02,
            f"{percentage(row.accuracy)}\n{row.correct}/{row.support}",
            ha="center",
            fontsize=10,
        )
    ax.set_xticks(range(len(SENSORS)), SENSORS, rotation=25, ha="right")  # pyright: ignore[reportUnknownMemberType]
    ax.set(title="Per-sensor identification accuracy", ylim=(0, 1.15), ylabel="Accuracy")
    figure.suptitle(  # pyright: ignore[reportUnknownMemberType]
        f"Sensor identification at the first post-onset alarm · fault onset {ONSET}\n"
        f"Detected episodes included: {detected}/{len(episodes)} · "
        f"overall accuracy: {percentage(report.accuracy)}"
    )
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "Missed faults and episodes with a pre-onset (false) alarm are excluded. "
        "Cells show counts and row percentages; "
        "bars show correct predictions / detected episodes for each true sensor.\n"
        "Sensor guesses use the same rolling error history as the alarm. "
        "N/A means no valid detected episodes for that sensor.",
        fontsize=9,
    )
    return figure


def evaluate(monitor: PredictorMonitor, agent: Agent, folder: Path) -> Path:
    if EPISODES < 1 or ONSET < 0:
        raise ValueError("EPISODES must be positive; ONSET must be nonnegative")
    folder.mkdir()
    episodes = [row for sensor in range(len(SENSORS)) for row in rollout(monitor, agent, sensor)]
    detected = [
        row
        for row in episodes
        if not row.pre_onset_alarm
        and row.first_alarm is not None
        and row.predicted_sensor is not None
    ]
    with (folder / "episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=asdict(episodes[0]))
        writer.writeheader()
        writer.writerows(asdict(row) for row in detected)
    report = classification_metrics(episodes)
    metrics = {
        "total_episodes": len(episodes),
        "evaluated_episodes": len(detected),
        "excluded_episodes": len(episodes) - len(detected),
        "labels": list(SENSORS),
        **asdict(report),
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    settings = {
        "monitor": type(monitor).__name__,
        "monitor_config": asdict(monitor.config),
        "threshold": monitor.threshold,
        "episodes_per_sensor": EPISODES,
        "seed": SEED,
        "onset": ONSET,
        "identification": "argmax rolling mean normalized sensor error at first post-onset alarm",
        "evaluation": (
            "complete episodes; missed faults and pre-onset false alarms "
            "excluded from classification"
        ),
    }
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    figure = report_figure(episodes)
    figure.savefig(folder / "classification.png", dpi=160)  # pyright: ignore[reportUnknownMemberType]
    plt.close(figure)
    print(
        f"Identification accuracy: {percentage(report.accuracy)} on {len(detected)} detected "
        f"episodes ({len(episodes) - len(detected)} excluded); saved {folder}",
        flush=True,
    )
    return folder


def evaluate_saved(path: Path | None = MODEL, monitor_path: Path | None = MONITOR) -> Path:
    torch.set_num_threads(1)
    path = model_path(path)
    monitor_path = monitor_path or latest_monitor(path.parent, PredictorMonitor.name)
    agent = load_agent(path)
    monitor = Monitor.load(monitor_path, agent)
    if not isinstance(monitor, PredictorMonitor):
        raise ValueError("Sensor identification requires a predictor monitor")
    folder = monitor_path / f"identification-{datetime.now():%Y%m%d-%H%M%S-%f}"
    return evaluate(monitor, agent, folder)


def main() -> None:
    evaluate_saved()


if __name__ == "__main__":
    main()
