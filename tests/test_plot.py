from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from faults import SENSORS
from plot import Row, fault_figure, plot, score_summary


def test_healthy_plot_shows_individual_episode_scores(tmp_path: Path) -> None:
    path = tmp_path / "episodes.csv"
    path.write_text(
        "condition,episode,return_,outcome\nhealthy,0,194.5,rest\nhealthy,1,-22.2,timeout\n"
    )
    with patch.object(Axes, "plot", autospec=True) as lines:
        output = plot(path)
    assert output.exists()
    assert any(
        list(call.args[1]) == [1, 2] and list(call.args[2]) == [194.5, -22.2]
        for call in lines.call_args_list
        if len(call.args) >= 3
    )


def test_fault_plot_separates_experiments_and_excludes_pre_fault_episodes() -> None:
    def row(condition: str, score: str, start: str = "100") -> Row:
        return {
            "condition": condition,
            "return_": score,
            "start_step": start,
            "end_step": "200",
            "onset": "50",
            "sigma_end": "0.1",
            "sensor": "3",
        }

    before = row("failure_x", "999", start="0")
    after = row("failure_x", "-100")
    rows = [row("healthy", "150"), row("noise_0.1", "50"), before, after]
    rows += [row(f"failure_{sensor}", "-50") for sensor in SENSORS[1:]]
    rows += [row("progressive_noise", "50"), row("progressive_failure", "-100")]
    with patch("plot.score_summary", wraps=score_summary) as summaries:
        figure = fault_figure(rows)
    assert len(figure.axes) == 4
    assert figure.axes[0].get_xlabel() == "Noise standard deviation σ"
    assert figure.axes[1].get_title() == "B  Frozen sensor"
    assert "vy" in figure.axes[3].get_title()
    assert any(call.args[0] == [after] for call in summaries.call_args_list)
    assert all(before not in call.args[0] for call in summaries.call_args_list)
    plt.close(figure)
