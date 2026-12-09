import csv
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.vec_env import VecEnv

from noisy_rl import train
from noisy_rl.agent import Agent
from noisy_rl.faults import EpisodeOutcome, Observation


class RewardedTimeout(gym.Env[Observation, int]):
    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1, 1, (8,), dtype=np.float32)
        self.action_space = cast(gym.Space[int], gym.spaces.Discrete(4))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        return np.zeros(8, dtype=np.float32), 100.0, False, True, {}


def tiny_agent(env: VecEnv, seed: int, device: str) -> Agent:
    return train.ALGORITHM(
        "MlpPolicy",
        env,
        seed=seed,
        device=device,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
    )


def tiny_lander(render_mode: str | None = None) -> EpisodeOutcome:
    return EpisodeOutcome(RewardedTimeout())


@pytest.mark.parametrize("resumed", [False, True])
def test_training_generates_reward_plot_after_logs_close(tmp_path: Path, resumed: bool) -> None:
    agent = Mock(
        num_timesteps=120,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        learning_rate=0.0003,
    )
    env = Mock()
    eval_env = Mock()

    def check_closed_logs(folder: Path, n_envs: int, start_step: int, window: int) -> Path:
        env.close.assert_called_once()
        eval_env.close.assert_called_once()
        agent.logger.close.assert_called_once()
        assert n_envs == 2
        assert start_step == (120 if resumed else 0)
        assert window == train.REWARD_WINDOW
        return folder / "training.png"

    with (
        patch.object(train, "RUNS", tmp_path),
        patch.object(train, "N_ENVS", 2),
        patch.object(train, "DEVICE", "cpu"),
        patch.object(train, "VISUALIZE", None),
        patch.object(train, "make_vec_env", side_effect=[env, eval_env]) as make_env,
        patch.object(train, "EvalCallback") as evaluate,
        patch.object(train, "new_agent", return_value=agent),
        patch.object(train, "load_agent", return_value=agent),
        patch.object(train, "configure"),
        patch.object(train.wandb, "init"),
        patch.object(train.wandb, "Artifact"),
        patch.object(train, "plot_training", side_effect=check_closed_logs) as plot,
    ):
        output = train.train(tmp_path / "checkpoint.zip" if resumed else None)
    assert output.name == "agent.zip"
    assert make_env.call_args_list[0].kwargs["monitor_kwargs"] == {
        "info_keywords": ("outcome", "is_success")
    }
    assert make_env.call_args_list[1].kwargs == {"n_envs": 1, "seed": train.EVAL_SEED}
    evaluate.assert_called_once_with(
        eval_env,
        n_eval_episodes=20,
        eval_freq=25_000,
        deterministic=True,
        log_path=str(output.parent / "training-evaluation"),
        best_model_save_path=str(output.parent / "training-evaluation"),
    )
    assert agent.learn.call_args.kwargs["callback"] is evaluate.return_value
    plot.assert_called_once_with(
        output.parent, n_envs=2, start_step=120 if resumed else 0, window=train.REWARD_WINDOW
    )


@pytest.mark.parametrize("visualize", [None, 10])
def test_training_runs_periodic_evaluation_and_saves_successes(
    tmp_path: Path,
    visualize: int | None,
) -> None:
    with (
        patch.object(train, "RUNS", tmp_path),
        patch.object(train, "N_ENVS", 2),
        patch.object(train, "TOTAL_STEPS", 16),
        patch.object(train, "EVAL_INTERVAL", 8),
        patch.object(train, "EVAL_EPISODES", 2),
        patch.object(train, "DEVICE", "cpu"),
        patch.object(train, "VISUALIZE", visualize),
        patch.object(train, "get_render_callback", return_value=Mock(return_value=True)),
        patch.object(train.pygame, "quit"),
        patch.object(train, "make_lander", side_effect=tiny_lander),
        patch.object(train, "new_agent", side_effect=tiny_agent),
        patch.object(train.wandb, "init"),
        patch.object(train.wandb, "Artifact"),
    ):
        output = train.train(None)
    assert output.exists()
    folder = output.parent / "training-evaluation"
    assert (folder / "best_model.zip").exists()
    with np.load(folder / "evaluations.npz", allow_pickle=False) as history:
        np.testing.assert_array_equal(history["timesteps"], [8, 16])
        np.testing.assert_array_equal(history["results"], [[100, 100], [100, 100]])
        np.testing.assert_array_equal(history["successes"], [[True, True], [True, True]])
    episode_count = 0
    for path in output.parent.glob("*.monitor.csv"):
        with path.open() as file:
            next(file)
            episode_count += len(list(csv.DictReader(file)))
    assert episode_count == 16  # Evaluation episodes are excluded from training logs.
    settings = json.loads((output.parent / "settings.json").read_text())
    assert settings["eval_interval"] == 8
    assert settings["eval_episodes"] == 2
    assert (output.parent / "training.png").stat().st_size > 0
