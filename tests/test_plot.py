import csv
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from noisy_rl.faults import SENSORS
from noisy_rl.plot import (
    ADDITIONAL_EXPERIMENTS,
    EXPERIMENTS,
    Row,
    align_return_axes,
    comparison_figure,
    fault_onset_heatmap_figure,
    fault_summary_figure,
    healthy_figure,
    onset_description,
    plot,
    plot_training,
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


def additional_rows() -> list[Row]:
    template = sample_rows()[0]
    rows = [
        dict(
            template,
            experiment="noise_growth_fixed_onset",
            growth_rate=str(rate),
            onset_low="100",
            onset_high="100",
            onset="100",
            return_=str(score),
        )
        for rate, score in ((0.00001, 200), (0.001, -100), (0.1, -500))
    ]
    for y, (low, high) in enumerate(
        (
            (0, 25),
            (25, 50),
            (50, 75),
            (75, 100),
            (100, 150),
            (150, 200),
            (200, 300),
            (300, 400),
            (400, 500),
            (500, 600),
            (600, 700),
            (700, 800),
            (800, 900),
            (900, 1000),
        )
    ):
        for x, name in enumerate(("healthy", "noise", *SENSORS)):
            for episode in range(2):
                rows.append(
                    dict(
                        template,
                        experiment="fault_onset_heatmap",
                        condition=f"{name}_onset_{low}_{high}",
                        onset_low=str(low),
                        onset_high=str(high),
                        onset=str(high),
                        length="50",
                        return_=str(y * 10 + x + episode * 2),
                        outcome="rest" if episode < (x + y) % 3 else "timeout",
                    )
                )
    return rows


def test_fixed_onset_scatter_preserves_each_rate_and_return() -> None:
    rows = [row for row in additional_rows() if row["experiment"] == "noise_growth_fixed_onset"]
    figure = comparison_figure("noise_growth_fixed_onset", rows, healthy=150)
    ax = figure.axes[0]
    np.testing.assert_array_equal(
        ax.collections[0].get_offsets(), [[0.00001, 200], [0.001, -100], [0.1, -500]]
    )
    assert ax.get_xscale() == "log"
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [
        "0.00001",
        "0.0001",
        "0.001",
        "0.01",
        "0.1",
    ]
    assert "100 episode steps" in ax.get_title()
    plt.close(figure)


def test_fixed_onset_scatter_marks_landing_crash_and_timeout() -> None:
    template = next(
        row for row in additional_rows() if row["experiment"] == "noise_growth_fixed_onset"
    )
    rows = [
        dict(template, outcome=outcome, growth_rate=str(rate), return_=str(score))
        for outcome, rate, score in (
            ("landed", 0.0001, 200),
            ("rest", 0.001, 150),
            ("crash_or_outside", 0.01, -200),
            ("timeout", 0.1, 0),
        )
    ]
    with patch.object(Axes, "scatter", autospec=True) as scatter:
        figure = comparison_figure("noise_growth_fixed_onset", rows, healthy=150)
    landing, crash, timeout = scatter.call_args_list
    assert landing.args[1:] == ([0.0001, 0.001], [200, 150])
    assert crash.args[1:] == ([0.01], [-200])
    assert timeout.args[1:] == ([0.1], [0])
    assert [(call.kwargs["marker"], call.kwargs["color"]) for call in scatter.call_args_list] == [
        ("o", "green"),
        ("x", "red"),
        ("s", "blue"),
    ]
    plt.close(figure)


def test_heatmap_groups_mean_returns_by_onset_and_condition() -> None:
    rows = [row for row in additional_rows() if row["experiment"] == "fault_onset_heatmap"]
    figure = fault_onset_heatmap_figure(list(reversed(rows)))
    ax = figure.axes[0]
    np.testing.assert_array_equal(
        ax.images[0].get_array(), [[y * 10 + x + 1 for x in range(8)] for y in range(14)]
    )
    assert [tick.get_text() for tick in ax.get_yticklabels()] == [
        "0–25",
        "25–50",
        "50–75",
        "75–100",
        "100–150",
        "150–200",
        "200–300",
        "300–400",
        "400–500",
        "500–600",
        "600–700",
        "700–800",
        "800–900",
        "900–1000",
    ]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [
        "Healthy",
        "Noise",
        *[f"Frozen\n{sensor.replace('_', ' ')}" for sensor in SENSORS],
    ]
    assert all("n=" not in text.get_text() for ax in figure.axes for text in ax.texts)
    assert "n=2 episodes per cell" in figure.get_supxlabel()
    np.testing.assert_array_equal(
        figure.axes[1].images[0].get_array(),
        [[50 * ((x + y) % 3) for x in range(8)] for y in range(14)],
    )
    assert figure.axes[1].images[0].get_clim() == (0, 100)
    assert figure.axes[2].get_ylabel() == "Mean episode return"
    assert figure.axes[3].get_ylabel() == "Landing success rate (%)"
    plt.close(figure)


def test_healthy_plot_shows_reward_distribution_and_outcome_rates() -> None:
    template = sample_rows()[0]
    rows = [
        dict(template, return_="300", outcome="rest"),
        dict(template, return_="100", outcome="rest"),
        dict(template, return_="-200", outcome="crash_or_outside"),
        dict(template, return_="0", outcome="timeout"),
    ]
    figure = healthy_figure(rows)
    rewards_ax, outcomes_ax = figure.axes
    assert sum(rect.get_width() for rect in rewards_ax.patches if isinstance(rect, Rectangle)) == 4
    assert rewards_ax.get_xlabel() == "Episode count"
    assert rewards_ax.get_ylabel() == "Episode return (total reward)"
    assert "Mean reward: 50.0" in rewards_ax.get_title()
    assert [rect.get_width() for rect in outcomes_ax.patches if isinstance(rect, Rectangle)] == [
        50,
        25,
        25,
    ]
    assert [text.get_text() for text in outcomes_ax.texts] == [
        "50.0% (2/4)",
        "25.0% (1/4)",
        "25.0% (1/4)",
    ]
    assert "4 episodes" in figure.get_suptitle()
    original_limits = [ax.get_ylim() for ax in figure.axes]
    align_return_axes([figure])
    assert [ax.get_ylim() for ax in figure.axes] == original_limits
    plt.close(figure)


@pytest.mark.parametrize("outcome", ["rest", "crash_or_outside", "timeout"])
def test_healthy_plot_handles_a_single_outcome(outcome: str) -> None:
    template = sample_rows()[0]
    figure = healthy_figure([dict(template, outcome=outcome)])
    widths = [rect.get_width() for rect in figure.axes[1].patches if isinstance(rect, Rectangle)]
    assert sorted(widths) == [0, 0, 100]
    plt.close(figure)


def test_training_plot_merges_parallel_episodes_and_uses_trailing_mean(tmp_path: Path) -> None:
    (tmp_path / "0.monitor.csv").write_text(
        '#{"t_start": 0}\nr,l,t,outcome\n10,3,1,timeout\n30,4,3,landed\n'
    )
    (tmp_path / "1.monitor.csv").write_text(
        '#{"t_start": 0}\nr,l,t,outcome\n20,5,2,landed\n50,4,4,crash_or_outside\n'
    )
    with patch.object(Axes, "plot", autospec=True, side_effect=Axes.plot) as lines:  # pyright: ignore[reportUnknownMemberType]
        output = plot_training(tmp_path, n_envs=2, start_step=100, window=2)
    reward_call, landing_call = lines.call_args_list
    assert reward_call.args[1] == landing_call.args[1] == [106, 110, 114, 118]
    assert reward_call.args[2] == [10, 15, 25, 40]
    assert landing_call.args[2] == [0, 50, 100, 50]
    assert landing_call.args[0].get_ylim() == (0, 100)
    assert output == tmp_path / "training.png"
    assert output.stat().st_size > 0
    assert not plt.get_fignums()


def test_training_plot_handles_no_completed_episodes(tmp_path: Path) -> None:
    (tmp_path / "0.monitor.csv").write_text('#{"t_start": 0}\nr,l,t\n')
    output = plot_training(tmp_path, n_envs=1)
    assert output.stat().st_size > 0
    assert not plt.get_fignums()


def test_training_plot_adds_separate_deterministic_evaluations(tmp_path: Path) -> None:
    (tmp_path / "0.monitor.csv").write_text("#{}\nr,l,t,outcome\n10,5,1,timeout\n20,5,2,landed\n")
    folder = tmp_path / "training-evaluation"
    folder.mkdir()
    np.savez(
        folder / "evaluations.npz",
        timesteps=[5, 10],
        results=[[100, 200], [200, 300]],
        successes=[[False, True], [True, True]],
    )
    with (
        patch.object(Axes, "plot", autospec=True, side_effect=Axes.plot) as lines,  # pyright: ignore[reportUnknownMemberType]
        patch.object(Axes, "errorbar", autospec=True) as errorbars,
        patch.object(Axes, "legend", autospec=True),
    ):
        output = plot_training(tmp_path, n_envs=1)
    evaluation = errorbars.call_args
    np.testing.assert_array_equal(evaluation.args[1], [5, 10])
    np.testing.assert_array_equal(evaluation.args[2], [150, 250])
    np.testing.assert_array_equal(evaluation.kwargs["yerr"], [50, 50])
    success = lines.call_args_list[-1]
    np.testing.assert_array_equal(success.args[2], [50, 100])
    assert success.args[0].get_ylim() == (0, 100)
    assert evaluation.args[0] is not lines.call_args_list[0].args[0]
    assert output.stat().st_size > 0
    assert not plt.get_fignums()


def test_training_plot_does_not_infer_success_from_old_episode_returns(tmp_path: Path) -> None:
    (tmp_path / "0.monitor.csv").write_text("#{}\nr,l,t\n300,5,1\n")
    with patch.object(Axes, "plot", autospec=True, side_effect=Axes.plot) as lines:  # pyright: ignore[reportUnknownMemberType]
        output = plot_training(tmp_path, n_envs=1)
    reward_call, landing_call = lines.call_args_list
    assert reward_call.args[2] == [300]
    assert np.isnan(landing_call.args[2]).all()
    assert landing_call.args[0].get_ylim() == (0, 5)
    assert output.stat().st_size > 0
    assert not plt.get_fignums()


def test_heatmap_footer_reports_unequal_sample_counts() -> None:
    rows = [row for row in additional_rows() if row["experiment"] == "fault_onset_heatmap"]
    figure = fault_onset_heatmap_figure(rows[1:])
    assert "Samples per cell: n=1–2" in figure.get_supxlabel()
    assert all("n=" not in text.get_text() for ax in figure.axes for text in ax.texts)
    plt.close(figure)


@pytest.mark.parametrize("include_additional", [False, True])
def test_plot_writes_separate_files(tmp_path: Path, include_additional: bool) -> None:
    rows = sample_rows() + (additional_rows() if include_additional else [])
    path = tmp_path / "episodes.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outputs = plot(path)
    expected = (*EXPERIMENTS, "fault_summary")
    if include_additional:
        expected += ADDITIONAL_EXPERIMENTS
    assert {output.name for output in outputs} == {f"{name}.png" for name in expected}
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
        dict(row, pink_noise="true") for row in sample_rows() if row["experiment"] == experiment
    ]
    figure = comparison_figure(experiment, rows, healthy=150)
    titles = [ax.get_title() for ax in figure.axes]
    titles.append(figure.get_suptitle())
    assert any("Pink noise" in title for title in titles)
    plt.close(figure)

    rows = [dict(row, pink_noise="false") for row in rows]
    figure = comparison_figure(experiment, rows, healthy=150)
    titles = [ax.get_title() for ax in figure.axes]
    titles.append(figure.get_suptitle())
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
    with patch("noisy_rl.plot.score_summary", wraps=score_summary) as summaries:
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
    axes = [
        axis for figure in figures for axis in figure.axes if axis.get_ylabel() == "Episode return"
    ]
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
