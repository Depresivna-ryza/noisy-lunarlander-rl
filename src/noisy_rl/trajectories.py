"""Healthy observation/action trajectories for training temporal monitors."""

import numpy as np
import torch
from torch import Tensor

from noisy_rl.agent import Agent, choose_action
from noisy_rl.faults import make_lander

type Trajectory = tuple[Tensor, Tensor]  # Observations [T, 8], connecting actions [T - 1].


def healthy_episodes(agent: Agent, episodes: int, seed: int) -> list[Trajectory]:
    trajectories: list[Trajectory] = []
    env = make_lander()
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            observations = [observation.copy()]
            actions: list[int] = []
            done = False
            while not done:
                action = choose_action(agent, observation)
                observation, _, terminated, truncated, _ = env.step(action)
                actions.append(action)
                observations.append(observation.copy())
                done = terminated or truncated
            trajectories.append(
                (torch.tensor(np.stack(observations)), torch.tensor(actions, dtype=torch.long))
            )
    finally:
        env.close()
    return trajectories
