"""Open a window and watch a saved agent. Close after EPISODES episodes."""

from pathlib import Path

import torch

from agent import choose_action, load_agent
from faults import make_lander

MODEL: Path | None = None
EPISODES = 3


def watch(path: Path | None = MODEL) -> None:
    torch.set_num_threads(1)
    agent = load_agent(path)
    env = make_lander(render_mode="human")
    for seed in range(EPISODES):
        observation, _ = env.reset(seed=seed)
        terminated, truncated = False, False
        while not (terminated or truncated):
            observation, _, terminated, truncated, _ = env.step(choose_action(agent, observation))
    env.close()


if __name__ == "__main__":
    watch()
