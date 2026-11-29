"""Plot a saved evaluation CSV; no simulation or training is launched."""

import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from agent import model_path
from faults import SENSORS

RESULTS: Path | None = None  # None selects latest evaluation of latest saved agent.
BLUE = "#0072B2"
ORANGE = "#D55E00"
type Row = dict[str, str]
# Local type-check ignores below cover Matplotlib's untyped **kwargs annotations.


def score_summary(rows: list[Row]) -> tuple[float, float]:
    values = [float(row["return_"]) for row in rows]
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def episode_curve(ax: Axes, rows: list[Row], title: str, color: str, healthy: float) -> None:
    ax.plot(  # pyright: ignore[reportUnknownMemberType]
        [int(row["end_step"]) for row in rows],
        [float(row["return_"]) for row in rows],
        "o-",
        color=color,
        markersize=4,
        linewidth=1.3,
        label="Episode return",
    )
    ax.axvline(int(rows[0]["onset"]), color="black", linestyle=":", label="Fault onset")  # pyright: ignore[reportUnknownMemberType]
    ax.axhline(healthy, color="0.4", linestyle="--", linewidth=1, label="Healthy mean")  # pyright: ignore[reportUnknownMemberType]
    ax.set(title=title, xlabel="Environment steps (episode end)", ylabel="Episode return")
    ax.set_xlim(left=0)
    ax.legend(fontsize=8, loc="best")  # pyright: ignore[reportUnknownMemberType]


def fault_figure(rows: list[Row]) -> Figure:
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    healthy_rows = [row for row in rows if row["condition"] == "healthy"]
    healthy, _ = score_summary(healthy_rows)

    # A: compare constant noise magnitudes on a numeric axis, including sigma=0.
    conditions = sorted(
        {row["condition"] for row in rows if row["condition"].startswith("noise_")},
        key=lambda name: float(name.removeprefix("noise_")),
    )
    noise_groups = [healthy_rows] + [
        [row for row in rows if row["condition"] == name] for name in conditions
    ]
    sigmas = [0.0] + [float(name.removeprefix("noise_")) for name in conditions]
    summaries = [score_summary(group) for group in noise_groups]
    ax = axes[0, 0]
    ax.errorbar(
        sigmas,
        [value for value, _ in summaries],
        yerr=[sd for _, sd in summaries],
        fmt="o-",
        color=BLUE,
        capsize=4,
        linewidth=1.3,
        label="Mean ± SD",
    )
    ax.set(
        title="A  Constant sensor noise",
        xlabel="Noise standard deviation σ",
        ylabel="Episode return",
    )
    ax.text(
        0.98,
        0.03,
        f"{len(healthy_rows)} episodes per noise level",
        transform=ax.transAxes,
        ha="right",
        fontsize=9,
        color="0.35",
    )

    # B: exclude episodes before onset and those that straddle it.
    labels = ("x position", "y position", "x velocity", "y velocity", "Angle", "Angular velocity")
    ax = axes[0, 1]
    for index, sensor in enumerate(SENSORS):
        selected = [
            row
            for row in rows
            if row["condition"] == f"failure_{sensor}"
            and int(row["start_step"]) >= int(row["onset"])
        ]
        if selected:
            average, sd = score_summary(selected)
            ax.scatter(
                [index] * len(selected),
                [float(row["return_"]) for row in selected],
                color=ORANGE,
                alpha=0.25,
                s=18,
                zorder=2,
            )
            ax.errorbar(index, average, yerr=sd, fmt="o", color=ORANGE, capsize=4, zorder=3)
        ax.text(
            index,
            -0.18,
            f"n={len(selected)}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=8,
            color="0.35",
        )
    ax.set_xticks(range(6), [name.replace(" ", "\n", 1) for name in labels])
    ax.set(title="B  Frozen sensor", xlabel="", ylabel="Episode return")

    # Use the same return scale for both controlled comparisons.
    low = min(axes[0, 0].get_ylim()[0], axes[0, 1].get_ylim()[0])
    high = max(200, axes[0, 0].get_ylim()[1], axes[0, 1].get_ylim()[1])
    for ax in (axes[0, 0], axes[0, 1]):
        ax.axhline(healthy, color="0.4", linestyle="--", linewidth=1, label="Healthy mean")
        ax.axhline(200, color="0.6", linestyle=":", linewidth=1, label="Score = 200")
        ax.set_ylim(low - 10, high + 10)
    axes[0, 0].legend(fontsize=8)

    noise = [row for row in rows if row["condition"] == "progressive_noise"]
    failure = [row for row in rows if row["condition"] == "progressive_failure"]
    episode_curve(axes[1, 0], noise, "C  Increasing noise over time", BLUE, healthy)
    axes[1, 0].text(
        0.98,
        0.03,
        f"Final σ = {float(noise[-1]['sigma_end']):.3f}",
        transform=axes[1, 0].transAxes,
        ha="right",
        fontsize=9,
        color="0.35",
    )
    sensor = SENSORS[int(failure[-1]["sensor"])]
    episode_curve(axes[1, 1], failure, f"D  Persistent failure: {sensor}", ORANGE, healthy)
    low = min(axes[1, 0].get_ylim()[0], axes[1, 1].get_ylim()[0])
    high = max(axes[1, 0].get_ylim()[1], axes[1, 1].get_ylim()[1])
    for ax in (axes[1, 0], axes[1, 1]):
        ax.set_ylim(low, high)
    figure.suptitle("LunarLander — sensor fault evaluation", fontsize=15)  # pyright: ignore[reportUnknownMemberType]
    figure.supxlabel(  # pyright: ignore[reportUnknownMemberType]
        "Whiskers: ±1 SD; faint dots: episodes.  B: only episodes entirely after onset.\n"
        "C–D: one run each, with separate time axes; the fault persists across episodes.",
        fontsize=9,
        color="0.35",
    )
    return figure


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


def plot(path: Path | None = RESULTS) -> Path:
    if path is None:
        path = sorted(model_path().parent.glob("evaluation-*/episodes.csv"))[-1]
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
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
        figure = (
            fault_figure(rows)
            if any(row["condition"] != "healthy" for row in rows)
            else healthy_figure(rows)
        )
        output = path.with_suffix(".png")
        # Matplotlib leaves savefig's **kwargs untyped.
        figure.savefig(output, dpi=160)  # pyright: ignore[reportUnknownMemberType]
        plt.close(figure)
    print(f"Saved {output}")
    return output


if __name__ == "__main__":
    plot()
