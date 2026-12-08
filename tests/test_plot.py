import csv
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes

from faults import SENSORS
from plot import (
    EXPERIMENTS,
    Row,
    align_return_axes,
    comparison_figure,
    fault_summary_figure,
    healthy_figure,
    onset_description,
    plot,
    score_summary,
)


def sample_rows() -> list[Row]:
    rows: list[Row] = []
    for experiment in EXPERIMENTS:
        conditions = SENSORS if experiment == "failure_sensor" else ("low", "high")
        for condition in conditions:
            for episode in range(2):
                rows.append(
                    {
                        "experiment": experiment,
                        "condition": condition,
                        "episode": str(episode),
                        "return_": str(100 - 150 * episode),
                        "outcome": "rest" if episode == 0 else "timeout",
                        "growth_rate": "0.001" if condition == "low" else "0.003",
                        "fixed_sigma": "0.1" if condition == "low" else "0.2",
                        "onset_low": "0" if condition == "low" else "100",
                        "onset_high": "0" if condition == "low" else "300",
                        "onset": "0" if condition == "low" else str(170 + 60 * episode),
                        "length": "100",
                    }
                )
    return rows


def test_healthy_plot_shows_individual_episode_scores() -> None:
    rows = [row for row in sample_rows() if row["experiment"] == "healthy"][:2]
    with patch.object(Axes, "plot", autospec=True) as lines:
        figure = healthy_figure(rows)
    assert any(
        list(call.args[1]) == [1, 2] and list(call.args[2]) == [100, -50]
        for call in lines.call_args_list
        if len(call.args) >= 3
    )
    plt.close(figure)


def test_plot_writes_seven_separate_files(tmp_path: Path) -> None:
    rows = sample_rows()
    path = tmp_path / "episodes.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outputs = plot(path)
    assert {output.name for output in outputs} == {
        f"{name}.png" for name in (*EXPERIMENTS, "fault_summary")
    }
    assert all(output.stat().st_size > 0 for output in outputs)
    assert not plt.get_fignums()


def test_growth_comparison_uses_numeric_parameters() -> None:
    rows = [row for row in sample_rows() if row["experiment"] == "noise_growth"]
    figure = comparison_figure("noise_growth", rows, healthy=150)
    np.testing.assert_array_equal(
        figure.axes[0].lines[0].get_xdata(), sorted({float(row["growth_rate"]) for row in rows})
    )
    plt.close(figure)


def test_fixed_noise_uses_a_box_for_each_sigma() -> None:
    rows = [row for row in sample_rows() if row["experiment"] == "noise_fixed"]
    with patch.object(Axes, "boxplot", autospec=True) as boxes:
        figure = comparison_figure("noise_fixed", rows, healthy=150)
    assert boxes.call_count == 1
    assert boxes.call_args.args[1] == [[100, -50], [100, -50]]
    assert boxes.call_args.kwargs["manage_ticks"] is False
    assert boxes.call_args.kwargs["showfliers"] is False
    assert [tick.get_text() for tick in figure.axes[0].get_xticklabels()] == ["0.1", "0.2"]
    assert "Mean ± SD" not in figure.axes[0].get_legend_handles_labels()[1]
    plt.close(figure)


@pytest.mark.parametrize("experiment", ["noise_growth", "noise_fixed", "noise_onset"])
def test_noise_plots_only_label_pink_noise_when_enabled(experiment: str) -> None:
    rows = [
        dict(row, pink_noise="true")
        for row in sample_rows()
        if row["experiment"] == experiment
    ]
    figure = comparison_figure(experiment, rows, healthy=150)
    titles = [ax.get_title() for ax in figure.axes]
    if figure._suptitle is not None:
        titles.append(figure._suptitle.get_text())
    assert any("Pink noise" in title for title in titles)
    plt.close(figure)

    rows = [dict(row, pink_noise="false") for row in rows]
    figure = comparison_figure(experiment, rows, healthy=150)
    titles = [ax.get_title() for ax in figure.axes]
    if figure._suptitle is not None:
        titles.append(figure._suptitle.get_text())
    assert all("Pink noise" not in title for title in titles)
    plt.close(figure)


@pytest.mark.parametrize("values", [[100.0], [100.0, 100.0]])
def test_fixed_noise_boxplot_handles_single_or_constant_returns(values: list[float]) -> None:
    template = next(row for row in sample_rows() if row["experiment"] == "noise_fixed")
    rows = [dict(template, return_=str(value)) for value in values]
    figure = comparison_figure("noise_fixed", rows, healthy=150)
    assert figure.axes[0].collections
    plt.close(figure)


@pytest.mark.parametrize("experiment", ["noise_onset", "failure_onset"])
def test_onset_scatter_uses_each_sampled_onset(experiment: str) -> None:
    rows = [row for row in sample_rows() if row["experiment"] == experiment]
    figure = comparison_figure(experiment, rows, healthy=150)
    assert len(figure.axes) == 2
    left, right = figure.axes
    assert left.get_ylim() == right.get_ylim()
    offsets = np.concatenate([collection.get_offsets() for collection in right.collections])
    assert sorted((float(x), float(y)) for x, y in offsets) == sorted(
        (int(row["onset"]), float(row["return_"])) for row in rows
    )
    assert right.get_xlabel() == "Sampled onset (episode steps)"
    plt.close(figure)


@pytest.mark.parametrize("experiment", ["noise_growth", "noise_fixed", "failure_sensor"])
def test_comparison_describes_recorded_onset_range(experiment: str) -> None:
    rows = [
        dict(row, onset_low="0", onset_high="1000")
        for row in sample_rows()
        if row["experiment"] == experiment
    ]
    figure = comparison_figure(experiment, rows, healthy=150)
    title = figure.axes[0].get_title()
    assert "0–1000 episode steps" in title
    assert "step zero" not in title
    assert (
        onset_description([dict(rows[0], onset_low="0", onset_high="0")])
        == "Fault onset: step zero"
    )
    plt.close(figure)


def test_onset_plot_includes_episodes_ending_before_fault() -> None:
    rows = [row for row in sample_rows() if row["experiment"] == "failure_onset"]
    with patch("plot.score_summary", wraps=score_summary) as summaries:
        figure = comparison_figure("failure_onset", rows, healthy=150)
    assert sum(len(call.args[0]) for call in summaries.call_args_list) == len(rows)
    assert [text.get_text().split("\n")[1] for text in figure.axes[0].get_xticklabels()] == [
        "2/2 reached onset",
        "0/2 reached onset",
    ]
    plt.close(figure)


def test_summary_pools_all_episodes_into_three_fault_types() -> None:
    rows = sample_rows()
    with patch.object(Axes, "boxplot", autospec=True) as boxes:
        figure = fault_summary_figure(rows)
    assert boxes.call_count == 1
    expected = [
        [
            float(row["return_"])
            for row in rows
            if row["experiment"] == mode or row["experiment"].startswith(f"{mode}_")
        ]
        for mode in ("healthy", "noise", "failure")
    ]
    assert boxes.call_args.args[1] == expected
    assert sum(map(len, expected)) == len(rows)
    assert boxes.call_args.kwargs["tick_labels"] == [
        f"{mode}\n(n={len(group)})"
        for mode, group in zip(("Healthy", "Noise", "Failure"), expected, strict=True)
    ]
    plt.close(figure)


def test_all_plots_share_return_limits_and_ticks_without_clipping() -> None:
    rows = sample_rows()
    # A large variation makes the mean ± SD extend beyond observed returns.
    rows[0]["return_"] = "-1000"
    figures = [healthy_figure([row for row in rows if row["experiment"] == "healthy"])]
    figures += [
        comparison_figure(
            experiment, [row for row in rows if row["experiment"] == experiment], healthy=25
        )
        for experiment in EXPERIMENTS
        if experiment != "healthy"
    ]
    figures.append(fault_summary_figure(rows))
    axes = [axis for figure in figures for axis in figure.axes]
    original_limits = [axis.get_ylim() for axis in axes]
    align_return_axes(figures)
    limits = axes[0].get_ylim()
    ticks = axes[0].get_yticks()
    for axis, (low, high) in zip(axes, original_limits, strict=True):
        assert axis.get_ylim() == limits
        np.testing.assert_array_equal(axis.get_yticks(), ticks)
        assert limits[0] <= low and limits[1] >= high
    for figure in figures:
        plt.close(figure)


def test_sensor_boxplot_groups_episodes_in_sensor_order() -> None:
    rows = [row for row in sample_rows() if row["experiment"] == "failure_sensor"]
    rows[0]["return_"] = "-500"
    with patch.object(Axes, "boxplot", autospec=True) as boxes:
        figure = comparison_figure("failure_sensor", list(reversed(rows)), healthy=150)
    assert len(figure.axes) == 1
    expected = [
        [float(row["return_"]) for row in rows if row["condition"] == sensor] for sensor in SENSORS
    ]
    assert [sorted(group) for group in boxes.call_args.args[1]] == [
        sorted(group) for group in expected
    ]
    assert boxes.call_args.kwargs["tick_labels"] == [
        f"{sensor.replace('_', ' ')}\n(n={len(group)})"
        for sensor, group in zip(SENSORS, expected, strict=True)
    ]
    assert sum(
        len(np.asarray(collection.get_offsets())) for collection in figure.axes[0].collections
    ) == len(rows)
    plt.close(figure)
