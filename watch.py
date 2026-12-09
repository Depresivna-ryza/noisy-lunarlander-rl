"""Open a window and watch a saved agent. Close after EPISODES episodes."""

from pathlib import Path

import torch

from agent import choose_action, load_agent
from faults import SensorFault, make_lander

MODEL: Path | None = None
EPISODES = 3


def watch(path: Path | None = MODEL) -> None:
    torch.set_num_threads(1)
    agent = load_agent(path)
    env = make_lander(render_mode="human")
    for seed in range(EPISODES):
        step = 0
        observation, _ = env.reset(seed=seed)
        terminated, truncated = False, False
        while not (terminated or truncated):
            observation, reward, terminated, truncated, _ = env.step(
                choose_action(agent, observation)
            )
            step += 1
            print(reward)
        print(step)
    env.close()


def watch_fault(sensor_fault: SensorFault, path: Path | None = MODEL) -> None:
    torch.set_num_threads(1)
    agent = load_agent(path)
    env = sensor_fault
    for seed in range(EPISODES):
        step = 0
        observation, _ = env.reset(seed=seed)
        terminated, truncated = False, False
        while not (terminated or truncated):
            observation, reward, terminated, truncated, _ = env.step(
                choose_action(agent, observation)
            )
            step += 1
            print(reward)
        print(step)
    env.close()


if __name__ == "__main__":
    # watch()
    watch_fault(
        # SensorFault(make_lander(render_mode="human"), "failure", onset_range=(100, 100), sensor=2)
        SensorFault(make_lander(), "noise", onset_range=(0, 400), growth_rate=0.001)
    )
