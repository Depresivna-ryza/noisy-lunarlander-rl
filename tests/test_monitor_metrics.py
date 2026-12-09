"""Detection counts and histograms use episodes, not alarmed timesteps."""

from dataclasses import replace
from typing import cast

import numpy as np
from matplotlib.patches import Rectangle

from noisy_rl.evaluate_monitor import (
    Episode,
    Trace,
    delay_figure,
    metric_counts,
    summarize_episode,
    summary_figure,
    summary_sensor_figure,
)
from noisy_rl.faults import SENSORS


def episode(index: int, onset: int | None, length: int, alarms: tuple[int, ...]) -> Episode:
    traces = [
        Trace("case", index, index, step, float(step), step in alarms) for step in range(length + 1)
    ]
    return summarize_episode(traces, onset, "timeout")


def test_counts_include_misses_and_separate_healthy_and_faulty_denominators() -> None:
    episodes = [
        episode(0, None, 100, (0, 1, 2)),
        episode(1, None, 100, ()),
        episode(2, 10, 300, (0, 60)),  # Pre-onset false alarm and a detection at delay 50.
        episode(3, 10, 300, (110,)),
        episode(4, 10, 300, (210,)),
        episode(5, 10, 300, (211,)),
        episode(6, 10, 300, (0,)),  # A pre-onset alarm does not count as a detection.
        episode(7, 400, 300, ()),  # Never exposed: excluded from fault metrics.
    ]
    counts = metric_counts(episodes)
    assert [(count, total) for _, count, total in counts] == [
        (1, 2),
        (1, 2),
        (2, 5),
        (1, 5),
        (2, 5),
        (3, 5),
        (4, 5),
        (1, 5),
    ]
    assert episodes[2].detection_delay == 50
    assert episodes[6].detection_delay is None


def test_plots_show_both_cases_and_histograms_contain_only_postonset_detections() -> None:
    episodes = [episode(0, None, 100, (0,)), episode(1, 10, 100, (0, 35)), episode(2, 10, 100, ())]
    cases = {"noise": episodes, "failure": episodes}
    summary = summary_figure(cases)
    assert [ax.get_title() for ax in summary.axes] == ["Noise", "Failure"]
    np.testing.assert_array_equal(
        [cast(Rectangle, bar).get_width() for bar in summary.axes[0].patches],
        [100, 0, 50, 50, 50, 50, 50, 50],
    )
    histogram = delay_figure(cases)
    for ax in histogram.axes:
        assert "detections: 1" in ax.get_title()
        assert sum(cast(Rectangle, bar).get_height() for bar in ax.patches) == 1
    assert histogram.axes[0].get_xlim() == histogram.axes[1].get_xlim()


def test_no_exposure_is_undefined_and_empty_histogram_is_valid() -> None:
    episodes = [episode(0, 100, 40, ())]
    assert all(total == 0 for _, _, total in metric_counts(episodes))
    cases = {"noise": episodes, "failure": episodes}
    summary = summary_figure(cases)
    assert all(text.get_text() == "N/A" for text in summary.axes[0].texts)
    histogram = delay_figure(cases)
    assert all(
        sum(cast(Rectangle, bar).get_height() for bar in ax.patches) == 0 for ax in histogram.axes
    )


def test_sensor_summary_uses_shared_healthy_baseline_and_individual_sensor_metrics() -> None:
    episodes = [
        replace(episode(0, None, 100, (0,)), condition="healthy"),
        replace(episode(1, None, 100, ()), condition="healthy"),
        *[
            replace(episode(index + 2, 10, 100, (20,) if index % 2 == 0 else ()), condition=sensor)
            for index, sensor in enumerate(SENSORS)
        ],
        replace(episode(8, 200, 100, ()), condition="x"),  # Unexposed: excluded.
    ]
    figure = summary_sensor_figure(episodes)
    assert len(figure.axes) == 6
    assert [ax.get_title() for ax in figure.axes] == [
        sensor.replace("_", " ").capitalize() for sensor in SENSORS
    ]
    for index, ax in enumerate(figure.axes):
        detected = index % 2 == 0
        np.testing.assert_array_equal(
            [cast(Rectangle, bar).get_width() for bar in ax.patches],
            [50, 50, 0, *[100 if detected else 0] * 4, 0 if detected else 100],
        )
        assert [text.get_text() for text in ax.texts][:2] == ["1/2", "1/2"]
        assert [text.get_text() for text in ax.texts][2] == "0/1"
        assert ax.get_xlim() == (0, 115)
