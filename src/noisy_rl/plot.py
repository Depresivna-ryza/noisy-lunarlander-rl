"""Create one figure per experiment from a saved evaluation CSV."""

import csv
from collections import deque
from math import ceil, floor, isfinite, log10
from pathlib import Path
from statistics import mean, stdev
from typing import cast

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from noisy_rl.agent import model_path
from noisy_rl.faults import SENSORS, summarize_outcomes

RESULTS: Path | None = None
BLUE = "#0072B2"
EXPERIMENTS = (
    "healthy",
    "noise_growth",
    "noise_fixed",
    "failure_sensor",
    "noise_onset",
    "failure_onset",
)
ADDITIONAL_EXPERIMENTS = ("noise_growth_fixed_onset", "fault_onset_heatmap")
type Row = dict[str, str]


def score_summary(rows: list[Row]) -> tuple[float, float]:
    values = [float(row["return_"]) for row in rows]
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def healthy_figure(rows: list[Row]) -> Figure:
    figure = plt.figure(figsize=(12, 5), layout="constrained")  # pyright: ignore[reportUnknownMemberType]
    rewards_ax = figure.add_subplot(1, 2, 1)
    outcomes_ax = figure.add_subplot(1, 2, 2)
    returns = [float(row["return_"]) for row in rows]
    average, sd = score_summary(rows)
    rewards_ax.hist(  # pyright: ignore[reportUnknownMemberType]
        returns, bins="auto", orientation="horizontal", color=BLUE, alpha=0.75, edgecolor="white"
    )
    rewards_ax.axhline(average, color="black", linestyle="--", label=f"Mean reward: {average:.1f}")  # pyright: ignore[reportUnknownMemberType]
    rewards_ax.axhline(200, color="gray", linestyle=":", label="Score = 200")  # pyright: ignore[reportUnknownMemberType]
    rewards_ax.set(
        title=f"Mean reward: {average:.1f} ± {sd:.1f} SD",
        xlabel="Episode count",
        ylabel="Episode return (total reward)",
    )
    rewards_ax.legend(fontsize=9)  # pyright: ignore[reportUnknownMemberType]
    outcomes = summarize_outcomes(row["outcome"] for row in rows)
    counts = outcomes.counts
    rates = [100 * rate for rate in outcomes.rates]
    outcomes_ax.barh(  # pyright: ignore[reportUnknownMemberType]
        [2, 1, 0],
        rates,
        color=["tab:green", "tab:red", "tab:orange"],
        alpha=0.8,
    )
    outcomes_ax.set_yticks(  # pyright: ignore[reportUnknownMemberType]
        [2, 1, 0],
        ["Landing success", "Crash / outside", "Timeout"],
    )
    for y, rate, count in zip([2, 1, 0], rates, counts, strict=True):
        outcomes_ax.text(  # pyright: ignore[reportUnknownMemberType]
            2,
            y,
            f"{rate:.1f}% ({count}/{len(rows)})",
            va="center",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    outcomes_ax.set(title="Episode outcomes", xlabel="Rate (%)", xlim=(0, 100))
    figure.suptitle(f"Healthy evaluation — {len(rows)} episodes")  # pyright: ignore[reportUnknownMemberType]
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "Landing success: received +100 landing reward, including at the time limit. "
        "Crash includes leaving the environment.",
        fontsize=9,
        color="0.35",
    )
    return figure


def plot_training(
    folder: Path,
    n_envs: int,
    start_step: int = 0,
    window: int = 50,
) -> Path:
    """Plot trailing episode rewards from closed per-environment SB3 monitor logs.

    Each vector step advances every environment, so an episode's cumulative length
    in its own monitor file times n_envs gives its completion training step.
    """
    if n_envs < 1 or window < 1:
        raise ValueError("n_envs and window must be positive")
    episodes: list[tuple[int, float, str | None]] = []
    for path in sorted(folder.glob("*.monitor.csv")):
        elapsed = 0
        with path.open(newline="") as file:
            reader = csv.DictReader(line for line in file if not line.startswith("#"))
            for row in reader:
                elapsed += int(row["l"])
                episodes.append(
                    (start_step + elapsed * n_envs, float(row["r"]), row.get("outcome"))
                )
    # Stable sorting preserves environment order when episodes finish on the same step.
    episodes.sort(key=lambda episode: episode[0])
    recent: deque[float] = deque(maxlen=window)
    recent_outcomes: deque[str | None] = deque(maxlen=window)
    averages: list[float] = []
    landing_rates: list[float] = []
    for _, reward, outcome in episodes:
        recent.append(reward)
        recent_outcomes.append(outcome)
        averages.append(mean(recent))
        known_outcomes = [value for value in recent_outcomes if value is not None]
        landing_rates.append(
            100 * summarize_outcomes(known_outcomes).landing_rate
            if len(known_outcomes) == len(recent_outcomes)
            else float("nan")
        )
    history_path = folder / "training-evaluation" / "evaluations.npz"
    has_evaluations = history_path.exists()
    figure = plt.figure(  # pyright: ignore[reportUnknownMemberType]
        figsize=(10, 10 if has_evaluations else 5), layout="constrained"
    )
    ax = figure.add_subplot(2 if has_evaluations else 1, 1, 1)
    success_ax = ax.twinx()  # pyright: ignore[reportUnknownMemberType]
    peak_landing_rate = max((rate for rate in landing_rates if isfinite(rate)), default=0)
    success_limit = min(100, max(5, ceil(peak_landing_rate * 1.2)))
    success_ax.set(ylabel="Landing success rate (%)", ylim=(0, success_limit))
    success_ax.yaxis.label.set_color("tab:green")
    success_ax.tick_params(axis="y", colors="tab:green")  # pyright: ignore[reportUnknownMemberType]
    ax.yaxis.label.set_color(BLUE)
    ax.tick_params(axis="y", colors=BLUE)  # pyright: ignore[reportUnknownMemberType]
    if episodes:
        reward_lines = ax.plot(  # pyright: ignore[reportUnknownMemberType]
            [step for step, _, _ in episodes],
            averages,
            color=BLUE,
            label="Mean episode reward",
        )
        success_lines = success_ax.plot(  # pyright: ignore[reportUnknownMemberType]
            [step for step, _, _ in episodes],
            landing_rates,
            color="tab:green",
            linestyle="--",
            label="Landing success rate",
        )
        ax.legend(handles=[*reward_lines, *success_lines], fontsize=9)  # pyright: ignore[reportUnknownMemberType]
    else:
        ax.text(  # pyright: ignore[reportUnknownMemberType]
            0.5,
            0.5,
            "No completed training episodes",
            transform=ax.transAxes,
            ha="center",
        )
    ax.set(
        title=f"Training: rolling mean over last {window} completed episodes",
        xlabel="Training step (total environment steps)",
        ylabel="Mean episode reward",
        xlim=(start_step, None if episodes else start_step + 1),
    )
    if has_evaluations:
        evaluation_ax = figure.add_subplot(2, 1, 2, sharex=ax)
        training_evaluation_panel(evaluation_ax, history_path)
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "Training uses stochastic actions; evaluations use deterministic actions. "
        "Green right axes show landing rates.\n"
        "Landing success: received +100 landing reward, even at the time limit."
        + (
            "\nLanding rate unavailable for older logs without recorded outcomes."
            if any(outcome is None for _, _, outcome in episodes)
            else ""
        ),
        fontsize=9,
        color="0.35",
    )
    output = folder / "training.png"
    figure.savefig(output, dpi=160)  # pyright: ignore[reportUnknownMemberType]
    plt.close(figure)
    print(f"Saved {output}")
    return output


def training_evaluation_panel(ax: Axes, path: Path) -> None:
    """Draw independent deterministic evaluations recorded by SB3's EvalCallback."""
    with np.load(path, allow_pickle=False) as history:
        steps = cast(NDArray[np.int64], history["timesteps"])
        rewards = cast(NDArray[np.float64], history["results"])
        successes = cast(NDArray[np.bool_], history["successes"])
    reward_lines = ax.errorbar(  # pyright: ignore[reportUnknownMemberType]
        steps,
        rewards.mean(axis=1),
        yerr=rewards.std(axis=1),
        fmt="o-",
        color=BLUE,
        capsize=3,
        label="Evaluation reward ± SD",
    )
    success_ax = ax.twinx()  # pyright: ignore[reportUnknownMemberType]
    success_lines = success_ax.plot(  # pyright: ignore[reportUnknownMemberType]
        steps,
        100 * successes.mean(axis=1),
        "s--",
        color="tab:green",
        label="Evaluation landing success",
    )
    success_ax.set(ylabel="Landing success rate (%)", ylim=(0, 100))
    success_ax.yaxis.label.set_color("tab:green")
    success_ax.tick_params(axis="y", colors="tab:green")  # pyright: ignore[reportUnknownMemberType]
    ax.set(
        title=f"Deterministic evaluation — {rewards.shape[1]} episodes per checkpoint",
        xlabel="Training step (total environment steps)",
        ylabel="Mean episode reward",
    )
    ax.yaxis.label.set_color(BLUE)
    ax.tick_params(axis="y", colors=BLUE)  # pyright: ignore[reportUnknownMemberType]
    ax.legend(handles=[reward_lines, *success_lines], fontsize=9)  # pyright: ignore[reportUnknownMemberType]


def onset_description(rows: list[Row]) -> str:
    ranges = sorted({(int(row["onset_low"]), int(row["onset_high"])) for row in rows})
    if ranges == [(0, 0)]:
        return "Fault onset: step zero"
    labels = [str(low) if low == high else f"{low}–{high}" for low, high in ranges]
    return f"Fault onset: {', '.join(labels)} episode steps (uniform, inclusive)"


def noise_description(rows: list[Row]) -> str:
    if rows and rows[0].get("pink_noise", "").lower() == "true":
        return "Pink noise"
    return ""


def comparison_figure(experiment: str, rows: list[Row], healthy: float) -> Figure:
    if experiment == "noise_growth_fixed_onset":
        return noise_growth_fixed_onset_figure(rows, healthy)
    if experiment == "failure_sensor":
        return failure_sensor_figure(rows, healthy)
    onset_experiment = experiment in ("noise_onset", "failure_onset")
    figure = plt.figure(  # pyright: ignore[reportUnknownMemberType]
        figsize=(16, 6) if onset_experiment else (10, 5), layout="constrained"
    )
    ax = figure.add_subplot(1, 2 if onset_experiment else 1, 1)
    scatter_ax = figure.add_subplot(1, 2, 2, sharey=ax) if onset_experiment else None
    groups = [
        [row for row in rows if row["condition"] == name]
        for name in dict.fromkeys(row["condition"] for row in rows)
    ]
    if experiment in ("noise_growth", "noise_fixed"):
        field = "growth_rate" if experiment == "noise_growth" else "fixed_sigma"
        groups.sort(key=lambda group: float(group[0][field]))
        positions = [float(group[0][field]) for group in groups]
        xlabel = (
            "Noise growth rate (σ per episode step)"
            if experiment == "noise_growth"
            else "Fixed noise standard deviation σ"
        )
        if experiment == "noise_growth" and min(positions) > 0:
            ax.set(xscale="log")
            ax.set_xticks(positions, [f"{value:g}" for value in positions])  # pyright: ignore[reportUnknownMemberType]
        title = "Growing sensor noise" if experiment == "noise_growth" else "Fixed sensor noise"
        noise_label = noise_description(rows)
        if noise_label:
            title += f" — {noise_label}"
        title += f"\n{onset_description(rows)}"
        if experiment == "noise_fixed":
            positions = list(range(len(groups)))
            ax.set_xticks(  # pyright: ignore[reportUnknownMemberType]
                positions, [f"{float(group[0]['fixed_sigma']):g}" for group in groups]
            )
    else:
        groups.sort(key=lambda group: (int(group[0]["onset_low"]), int(group[0]["onset_high"])))
        positions = list(range(len(groups)))
        labels = [f"{group[0]['onset_low']}–{group[0]['onset_high']}" for group in groups]
        xlabel = "Onset range (episode steps, uniform inclusive)"
        title = (
            "Growing noise: onset timing"
            if experiment == "noise_onset"
            else "Sensor failure: onset timing"
        )
        # Keep episodes ending before onset: they are part of the onset-range experiment.
        for index, group in enumerate(groups):
            exposed = sum(int(row["length"]) >= int(row["onset"]) for row in group)
            labels[index] += f"\n{exposed}/{len(group)} reached onset"
        ax.set_xticks(positions, labels, fontsize=9)  # pyright: ignore[reportUnknownMemberType]
        if experiment == "noise_onset":
            title += f" (growth rate {float(rows[0]['growth_rate']):g})"
            noise_label = noise_description(rows)
            if noise_label:
                title += f" — {noise_label}"
    if experiment == "noise_fixed":
        ax.boxplot(  # pyright: ignore[reportUnknownMemberType]
            [[float(row["return_"]) for row in group] for group in groups],
            positions=positions,
            widths=0.7,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,  # All episodes are already drawn as dots below.
            boxprops={"facecolor": "#0072B240", "edgecolor": BLUE},
            medianprops={"color": BLUE, "linewidth": 2},
        )
    else:
        summaries = [score_summary(group) for group in groups]
        ax.errorbar(  # pyright: ignore[reportUnknownMemberType]
            positions,
            [value for value, _ in summaries],
            yerr=[sd for _, sd in summaries],
            fmt="o-",
            color=BLUE,
            capsize=4,
            label="Mean ± SD",
        )
    for position, group in zip(positions, groups, strict=True):
        ax.scatter(  # pyright: ignore[reportUnknownMemberType]
            [position] * len(group),
            [float(row["return_"]) for row in group],
            color=BLUE,
            alpha=0.25,
            s=18,
        )
    ax.set(title=title, xlabel=xlabel, ylabel="Episode return")
    if scatter_ax is not None:
        figure.suptitle(title)  # pyright: ignore[reportUnknownMemberType]
        ax.set(title="Grouped by onset range")
        for reached, marker, color, label in (
            (True, "o", BLUE, "Reached onset"),
            (False, "x", "0.5", "Ended before onset"),
        ):
            selected = [row for row in rows if (int(row["length"]) >= int(row["onset"])) == reached]
            if selected:
                scatter_ax.scatter(  # pyright: ignore[reportUnknownMemberType]
                    [int(row["onset"]) for row in selected],
                    [float(row["return_"]) for row in selected],
                    marker=marker,
                    color=color,
                    alpha=0.6,
                    s=25,
                    label=label,
                )
        scatter_ax.set(
            title="Individual episodes by sampled onset",
            xlabel="Sampled onset (episode steps)",
            xlim=(0, None),
        )
    for panel in figure.axes:
        panel.axhline(healthy, color="0.4", linestyle="--", label="Healthy mean")  # pyright: ignore[reportUnknownMemberType]
        panel.axhline(200, color="0.6", linestyle=":", label="Score = 200")  # pyright: ignore[reportUnknownMemberType]
        panel.legend(fontsize=8)  # pyright: ignore[reportUnknownMemberType]
    caption = "Dots: individual episodes; whiskers: ±1 SD. Faults reset each episode."
    if experiment == "noise_fixed":
        caption = (
            "Boxes: middle 50%; line: median; whiskers: 1.5 × IQR; dots: episodes. "
            "Faults reset each episode."
        )
    figure.supxlabel(caption, fontsize=9, color="0.35")  # pyright: ignore[reportUnknownMemberType]
    return figure


def noise_growth_fixed_onset_figure(rows: list[Row], healthy: float) -> Figure:
    figure, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for outcomes, marker, color, label in (
        (("landed", "rest"), "o", "green", "Successful landing"),
        (("crash_or_outside",), "x", "red", "Crash / out of bounds"),
        (("timeout",), "s", "blue", "Timeout"),
    ):
        selected = [row for row in rows if row["outcome"] in outcomes]
        if selected:
            ax.scatter(  # pyright: ignore[reportUnknownMemberType]
                [float(row["growth_rate"]) for row in selected],
                [float(row["return_"]) for row in selected],
                marker=marker,
                color=color,
                alpha=0.65,
                s=25,
                label=label,
            )
    ax.axhline(healthy, color="0.4", linestyle="--", label="Healthy mean")  # pyright: ignore[reportUnknownMemberType]
    ax.axhline(200, color="0.6", linestyle=":", label="Score = 200")  # pyright: ignore[reportUnknownMemberType]
    title = "Growing sensor noise: fixed onset"
    if noise_description(rows):
        title += f" — {noise_description(rows)}"
    ax.set(
        xscale="log",
        xlabel="Noise growth rate (σ per episode step)",
        ylabel="Episode return",
        title=f"{title}\n{onset_description(rows)}",
    )
    rates = [float(row["growth_rate"]) for row in rows]
    exponents = range(floor(log10(min(rates))), ceil(log10(max(rates))) + 1)
    ax.set_xticks(  # pyright: ignore[reportUnknownMemberType]
        [10.0**exponent for exponent in exponents],
        [f"{10.0**exponent:.{max(0, -exponent)}f}" for exponent in exponents],
    )
    ax.set_xticks([], minor=True)  # pyright: ignore[reportUnknownMemberType]
    ax.legend(fontsize=8)  # pyright: ignore[reportUnknownMemberType]
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "Markers: individual episodes, including episodes ending before onset. "
        "Faults reset each episode.",
        fontsize=9,
        color="0.35",
    )
    return figure


def fault_onset_heatmap_figure(rows: list[Row]) -> Figure:
    ranges = sorted({(int(row["onset_low"]), int(row["onset_high"])) for row in rows})
    figure = plt.figure(  # pyright: ignore[reportUnknownMemberType]
        figsize=(20, max(7, 2 + 0.65 * len(ranges))), layout="constrained"
    )
    reward_ax = figure.add_subplot(1, 2, 1)
    success_ax = figure.add_subplot(1, 2, 2, sharey=reward_ax)
    conditions = ("healthy", "noise", *SENSORS)
    rewards: list[list[float]] = []
    successes: list[list[float]] = []
    counts: list[list[int]] = []
    for low, high in ranges:
        groups = [
            [
                row
                for row in rows
                if (int(row["onset_low"]), int(row["onset_high"])) == (low, high)
                and row["condition"] == f"{condition}_onset_{low}_{high}"
            ]
            for condition in conditions
        ]
        rewards.append([score_summary(group)[0] if group else float("nan") for group in groups])
        successes.append(
            [
                100 * summarize_outcomes(row["outcome"] for row in group).landing_rate
                if group
                else float("nan")
                for group in groups
            ]
        )
        counts.append([len(group) for group in groups])
    for ax, values, is_success in ((reward_ax, rewards, False), (success_ax, successes, True)):
        ax.grid(False)  # pyright: ignore[reportUnknownMemberType]
        image = ax.imshow(  # pyright: ignore[reportUnknownMemberType]
            values,
            aspect="auto",
            cmap="viridis",
            vmin=0 if is_success else None,
            vmax=100 if is_success else None,
        )
        label = "Landing success rate (%)" if is_success else "Mean episode return"
        figure.colorbar(image, ax=ax, label=label)  # pyright: ignore[reportUnknownMemberType]
        ax.set_xticks(  # pyright: ignore[reportUnknownMemberType]
            range(len(conditions)),
            ["Healthy", "Noise", *[f"Frozen\n{sensor.replace('_', ' ')}" for sensor in SENSORS]],
        )
        ax.set_yticks(  # pyright: ignore[reportUnknownMemberType]
            range(len(ranges)), [f"{low}–{high}" for low, high in ranges]
        )
        for y, row_values in enumerate(values):
            for x, value in enumerate(row_values):
                label_value = f"{value:.1f}%" if is_success else f"{value:.1f}"
                ax.text(  # pyright: ignore[reportUnknownMemberType]
                    x,
                    y,
                    label_value if counts[y][x] else "No data",
                    ha="center",
                    va="center",
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.35, "edgecolor": "none"},
                )
        ax.set(title=label, xlabel="Condition")
    reward_ax.set(ylabel="Sampled onset range (episode steps)")
    noise_rows = [row for row in rows if row["condition"].startswith("noise_onset_")]
    title = "Fault onset: episode reward and landing success"
    if noise_rows:
        title += f"\nNoise growth rate: {float(noise_rows[0]['growth_rate']):g}"
        if noise_description(noise_rows):
            title += f" — {noise_description(noise_rows)}"
    figure.suptitle(title)  # pyright: ignore[reportUnknownMemberType]
    sizes = [count for row_counts in counts for count in row_counts]
    sample_label = (
        f"n={sizes[0]} episodes per cell."
        if len(set(sizes)) == 1
        else f"Samples per cell: n={min(sizes)}–{max(sizes)}."
    )
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        f"{sample_label} Onsets sampled uniformly within each inclusive range; "
        "episodes ending before onset are included.\n"
        "Landing success: received +100 landing reward, including at the time limit. "
        "Healthy column is the baseline; no fault is applied.",
        fontsize=9,
        color="0.35",
    )
    return figure


def failure_sensor_figure(rows: list[Row], healthy: float) -> Figure:
    figure, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    groups = [
        [float(row["return_"]) for row in rows if row["condition"] == sensor] for sensor in SENSORS
    ]
    ax.boxplot(  # pyright: ignore[reportUnknownMemberType]
        groups,
        tick_labels=[
            f"{sensor.replace('_', ' ')}\n(n={len(group)})"
            for sensor, group in zip(SENSORS, groups, strict=True)
        ],
        patch_artist=True,
        showfliers=False,  # Individual episode dots include the outliers.
        boxprops={"facecolor": "#0072B240", "edgecolor": BLUE},
        medianprops={"color": BLUE, "linewidth": 2},
    )
    for position, group in enumerate(groups, start=1):
        ax.scatter(  # pyright: ignore[reportUnknownMemberType]
            [position] * len(group),
            group,
            color=BLUE,
            alpha=0.25,
            s=18,
        )
    ax.axhline(healthy, color="0.4", linestyle="--", label="Healthy mean")  # pyright: ignore[reportUnknownMemberType]
    ax.axhline(200, color="0.6", linestyle=":", label="Score = 200")  # pyright: ignore[reportUnknownMemberType]
    ax.set(
        title=f"Frozen sensor: episode returns\n{onset_description(rows)}",
        xlabel="Frozen sensor",
        ylabel="Episode return",
    )
    ax.legend(fontsize=8)  # pyright: ignore[reportUnknownMemberType]
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "Boxes: middle 50%; line: median; whiskers: 1.5 × IQR; dots: episodes. "
        "Faults reset each episode.",
        fontsize=9,
        color="0.35",
    )
    return figure


def fault_summary_figure(rows: list[Row]) -> Figure:
    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    modes = ("healthy", "noise", "failure")
    groups = [
        [
            float(row["return_"])
            for row in rows
            if row["experiment"] == mode or row["experiment"].startswith(f"{mode}_")
        ]
        for mode in modes
    ]
    ax.boxplot(  # pyright: ignore[reportUnknownMemberType]
        groups,
        tick_labels=[
            f"{mode.capitalize()}\n(n={len(group)})"
            for mode, group in zip(modes, groups, strict=True)
        ],
        patch_artist=True,
        boxprops={"facecolor": "#0072B240", "edgecolor": BLUE},
        medianprops={"color": BLUE, "linewidth": 2},
        flierprops={"marker": "o", "markersize": 4, "alpha": 0.4},
    )
    ax.axhline(200, color="0.6", linestyle=":", label="Score = 200")  # pyright: ignore[reportUnknownMemberType]
    ax.set(title="Healthy, noise, and failure: episode returns", ylabel="Episode return")
    ax.legend(fontsize=8)  # pyright: ignore[reportUnknownMemberType]
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "All conditions pooled within each fault type; each episode has equal weight.\n"
        "Boxes: middle 50%; line: median; whiskers: 1.5 × IQR; dots: outliers.",
        fontsize=9,
        color="0.35",
    )
    return figure


def align_return_axes(figures: list[Figure]) -> None:
    axes = [
        axis for figure in figures for axis in figure.axes if axis.get_ylabel() == "Episode return"
    ]
    if not axes:
        return
    # Include automatic margins, error bars, outliers, and reference lines.
    low = min(axis.get_ylim()[0] for axis in axes)
    high = max(axis.get_ylim()[1] for axis in axes)
    axes[0].set_ylim(low, high)
    ticks = axes[0].get_yticks()
    for axis in axes:
        axis.set_yticks(ticks)  # pyright: ignore[reportUnknownMemberType]
        axis.set_ylim(low, high)


def plot(path: Path | None = RESULTS) -> list[Path]:
    if path is None:
        path = sorted(model_path().parent.glob("evaluation-*/episodes.csv"))[-1]
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or "experiment" not in rows[0]:
        raise ValueError("Expected an evaluation CSV; rerun evaluate.py to create one.")
    missing = set(EXPERIMENTS) - {row["experiment"] for row in rows}
    if missing:
        raise ValueError(f"Missing experiments: {', '.join(sorted(missing))}")
    healthy_rows = [row for row in rows if row["experiment"] == "healthy"]
    healthy, _ = score_summary(healthy_rows)
    outputs: list[Path] = []
    figures: list[tuple[str, Figure]] = []
    with plt.rc_context(  # pyright: ignore[reportUnknownMemberType]
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.2,
            "font.size": 10,
        }
    ):
        additional = [
            experiment
            for experiment in ADDITIONAL_EXPERIMENTS
            if any(row["experiment"] == experiment for row in rows)
        ]
        for experiment in (*EXPERIMENTS, *additional, "fault_summary"):
            selected = [row for row in rows if row["experiment"] == experiment]
            if experiment == "fault_summary":
                figure = fault_summary_figure(rows)
            elif experiment == "fault_onset_heatmap":
                figure = fault_onset_heatmap_figure(selected)
            elif experiment == "healthy":
                figure = healthy_figure(selected)
            else:
                figure = comparison_figure(experiment, selected, healthy)
            figures.append((experiment, figure))
        align_return_axes([figure for name, figure in figures if name != "fault_onset_heatmap"])
        for experiment, figure in figures:
            output = path.parent / f"{experiment}.png"
            figure.savefig(output, dpi=160)  # pyright: ignore[reportUnknownMemberType]
            plt.close(figure)
            outputs.append(output)
            print(f"Saved {output}")
    return outputs


def main() -> None:
    plot()


if __name__ == "__main__":
    main()
