"""The small SB3-specific seam: construction, persistence, and action selection."""

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from noisy_rl.faults import Observation

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
ALGORITHM = PPO
type Agent = PPO


def new_agent(env: VecEnv, seed: int, device: str) -> PPO:
    return ALGORITHM(
        "MlpPolicy",
        env,
        device=device,
        seed=seed,
        verbose=1,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.01,
    )


def model_path(path: Path | None = None) -> Path:
    return path if path is not None else sorted(RUNS.glob("*/agent.zip"))[-1]


def load_agent(
    path: Path | None = None,
    device: str = "cpu",
    env: VecEnv | None = None,
) -> PPO:
    # SB3 leaves its **kwargs untyped; the arguments we use are typed.
    return ALGORITHM.load(model_path(path), device=device, env=env)  # pyright: ignore[reportUnknownMemberType]


def choose_action(agent: PPO, observation: Observation) -> int:
    action, _ = agent.predict(observation, deterministic=True)
    return int(np.asarray(action).item())
