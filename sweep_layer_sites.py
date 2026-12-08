"""Compare activation sites for the layer monitor on one saved PPO agent.

Every site is fitted on the same healthy rollouts and scored on the same healthy,
noise, and per-sensor failure episodes. Plots are skipped; use
evaluate_layer_monitor.py for a full report of the chosen site.
"""

import csv
from datetime import datetime
from pathlib import Path

import torch

import evaluate_monitor
import layer_mahalanobis
from agent import Agent, load_agent, model_path
from faults import SENSORS, SensorFault, make_lander
from layer_mahalanobis import LayerMahalanobisMonitor

MODEL: Path | None = None
SITES = layer_mahalanobis.SITES
EPISODES = 20


def condition(
    monitor: LayerMahalanobisMonitor, agent: Agent, env: SensorFault, name: str
) -> evaluate_monitor.Summary:
    return evaluate_monitor.summarize(evaluate_monitor.rollout(monitor, agent, env, name)[1])[0]


def measure(monitor: LayerMahalanobisMonitor, agent: Agent) -> dict[str, object]:
    healthy = condition(monitor, agent, SensorFault(make_lander(), "healthy"), "healthy")
    noise = condition(
        monitor,
        agent,
        SensorFault(
            make_lander(),
            "noise",
            onset_range=evaluate_monitor.ONSET_RANGE,
            growth_rate=evaluate_monitor.GROWTH_RATE_SIGMA,
        ),
        "noise",
    )
    row: dict[str, object] = {
        "site": monitor.site,
        "threshold": monitor.threshold,
        "healthy_false_alarm_step_rate": healthy.false_alarm_step_rate,
        "healthy_episodes_with_false_alarms": healthy.episodes_with_false_alarms,
        "noise_detected": noise.detected_episodes,
        "noise_exposed": noise.exposed_episodes,
        "noise_mean_delay": noise.mean_detection_delay,
    }
    detected = 0
    exposed = 0
    for sensor, name in enumerate(SENSORS):
        summary = condition(
            monitor,
            agent,
            SensorFault(
                make_lander(), "failure", onset_range=evaluate_monitor.ONSET_RANGE, sensor=sensor
            ),
            name,
        )
        row[f"{name}_detected"] = summary.detected_episodes
        row[f"{name}_exposed"] = summary.exposed_episodes
        row[f"{name}_mean_delay"] = summary.mean_detection_delay
        detected += summary.detected_episodes
        exposed += summary.exposed_episodes
    row["failure_detected"] = detected
    row["failure_exposed"] = exposed
    print(
        f"{monitor.site:14s} threshold={monitor.threshold:8.3f} "
        f"healthy_alarms={100 * healthy.false_alarm_step_rate:5.2f}% "
        f"noise={noise.detected_episodes}/{noise.exposed_episodes} "
        f"failure={detected}/{exposed}",
        flush=True,
    )
    return row


def main() -> None:
    torch.set_num_threads(1)
    evaluate_monitor.EPISODES = EPISODES
    path = model_path(MODEL)
    agent = load_agent(path)
    observations = layer_mahalanobis.healthy_observations(
        agent, layer_mahalanobis.TRAIN_EPISODES, layer_mahalanobis.TRAIN_SEED
    )
    calibration = layer_mahalanobis.healthy_observations(
        agent, layer_mahalanobis.CALIBRATION_EPISODES, layer_mahalanobis.CALIBRATION_SEED
    )
    rows: list[dict[str, object]] = []
    for site in SITES:
        monitor = LayerMahalanobisMonitor(site)
        monitor.agent = agent
        monitor.fit(observations, calibration)
        rows.append(measure(monitor, agent))
    folder = path.parent / f"sweep-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir()
    output = folder / "sites.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
