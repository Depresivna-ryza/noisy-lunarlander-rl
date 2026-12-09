"""Create one figure per experiment from a saved evaluation CSV."""

import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from noisy_rl.agent import model_path
from noisy_rl.faults import SENSORS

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
type Row = dict[str, str]


def score_summary(rows: list[Row]) -> tuple[float, float]:
    values = [float(row["return_"]) for row in rows]
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def healthy_figure(rows: list[Row]) -> Figure:
    figure, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    episodes = [int(row["episode"]) + 1 for row in rows]
    returns = [float(row["return_"]) for row in rows]
    ax.plot(episodes, returns, color="lightgray", zorder=1)  # pyright: ignore[reportUnknownMemberType]
    for outcome, marker, color in (
        ("rest", "o", "tab:green"),
        ("timeout", "s", "tab:orange"),
        ("crash_or_outside", "x", "tab:red"),
    ):
        selected = [row for row in rows if row["outcome"] == outcome]
        if selected:
            ax.scatter(  # pyright: ignore[reportUnknownMemberType]
                [int(row["episode"]) + 1 for row in selected],
                [float(row["return_"]) for row in selected],
                marker=marker,
                color=color,
                label=outcome,
            )
    ax.axhline(mean(returns), color=BLUE, linestyle=":", label=f"Mean return ({mean(returns):.1f})")  # pyright: ignore[reportUnknownMemberType]
    ax.axhline(200, color="gray", linestyle="--", label="Score = 200")  # pyright: ignore[reportUnknownMemberType]
    ax.set(
        xticks=episodes,
        xlabel="Evaluation episode",
        ylabel="Episode return",
        title="Healthy evaluation of one saved agent",
    )
    ax.legend()  # pyright: ignore[reportUnknownMemberType]
    return figure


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
    axes = [axis for figure in figures for axis in figure.axes]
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
        raise ValueError("Expected a six-experiment CSV; rerun evaluate.py to create one.")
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
        for experiment in (*EXPERIMENTS, "fault_summary"):
            selected = [row for row in rows if row["experiment"] == experiment]
            if experiment == "fault_summary":
                figure = fault_summary_figure(rows)
            elif experiment == "healthy":
                figure = healthy_figure(selected)
            else:
                figure = comparison_figure(experiment, selected, healthy)
            figures.append((experiment, figure))
        align_return_axes([figure for _, figure in figures])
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
