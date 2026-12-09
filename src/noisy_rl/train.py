"""Edit these constants, then run `uv run train`."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pygame
import torch
import wandb
from numpy.typing import NDArray
from stable_baselines3.common.callbacks import BaseCallback, ConvertCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecEnv

from noisy_rl.agent import ALGORITHM, RUNS, load_agent, new_agent
from noisy_rl.faults import make_lander
from noisy_rl.plot import plot_training

SEED = 42
DEVICE: str = "cpu"
TOTAL_STEPS = 1_000_000
N_ENVS = 16
VISUALIZE: int | None = None
CHECKPOINT: Path | None = None  # Path("runs/<timestamp>/agent.zip") to resume.
WANDB_PROJECT = "noisy-rl"
WANDB_ENTITY: str | None = None  # Your W&B username/team, or the account default.
REWARD_WINDOW = 50  # Completed episodes in the training plot's trailing mean.
EVAL_INTERVAL = 50_000  # Total training environment steps between evaluations.
EVAL_EPISODES = 20
EVAL_SEED = 20_000  # Separate from training and the final evaluation seeds.


def train(checkpoint: Path | None = CHECKPOINT) -> Path:
    torch.set_num_threads(4)
    if DEVICE == "cuda":
        # Fail explicitly instead of SB3 silently falling back to CPU.
        print(f"Training on {torch.cuda.get_device_name(0)}")
    folder = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    n_envs = 1 if VISUALIZE is not None else N_ENVS
    env = make_vec_env(
        make_lander,
        n_envs=n_envs,
        seed=SEED,
        monitor_dir=str(folder),
        monitor_kwargs={"info_keywords": ("outcome", "is_success")},
        env_kwargs={"render_mode": "rgb_array" if VISUALIZE is not None else None},
    )
    eval_env: VecEnv | None = None
    try:
        evaluation_folder = folder / "training-evaluation"
        eval_env = make_vec_env(make_lander, n_envs=1, seed=EVAL_SEED)
        evaluation_callback = EvalCallback(
            eval_env,
            n_eval_episodes=EVAL_EPISODES,
            eval_freq=max(EVAL_INTERVAL // n_envs, 1),
            deterministic=True,
            log_path=str(evaluation_folder),
            best_model_save_path=str(evaluation_folder),
        )
        if checkpoint is None:
            agent = new_agent(env, SEED, DEVICE)
        else:
            agent = load_agent(checkpoint, env=env, device=DEVICE)
        start_step = 0 if checkpoint is None else cast(int, agent.num_timesteps)  # pyright: ignore[reportUnknownMemberType]
        settings = {
            "seed": SEED,
            "device": DEVICE,
            "steps": TOTAL_STEPS,
            "n_envs": n_envs,
            "visualize": VISUALIZE,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "start_step": start_step,
            "reward_window": REWARD_WINDOW,
            "eval_interval": EVAL_INTERVAL,
            "eval_episodes": EVAL_EPISODES,
            "eval_seed": EVAL_SEED,
            "eval_deterministic": True,
            "algorithm": ALGORITHM.__name__,
            "n_steps": agent.n_steps,
            "batch_size": agent.batch_size,
            "n_epochs": agent.n_epochs,
            "gamma": agent.gamma,
            "gae_lambda": agent.gae_lambda,
            "ent_coef": agent.ent_coef,
            "learning_rate": agent.learning_rate,
        }
        (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        with wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=folder.name,
            config=settings,
            dir=str(folder),
            sync_tensorboard=True,
            job_type="train",
        ) as run:
            agent.set_logger(configure(str(folder), ["stdout", "csv", "tensorboard"]))
            try:
                callback: BaseCallback | list[BaseCallback] = evaluation_callback
                if VISUALIZE is not None:
                    callback = [
                        evaluation_callback,
                        ConvertCallback(get_render_callback(VISUALIZE, env)),
                    ]
                # SB3's optional callback annotation contains an unknown return type.
                agent.learn(  # pyright: ignore[reportUnknownMemberType]
                    total_timesteps=TOTAL_STEPS,
                    reset_num_timesteps=checkpoint is None,
                    callback=callback,
                )
                path = folder / "agent.zip"
                agent.save(path)
                artifact = wandb.Artifact(f"agent-{run.id}", type="model")
                artifact.add_file(str(path))
                artifact.add_file(str(folder / "settings.json"))
                run.log_artifact(artifact)
            finally:
                agent.logger.close()
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()
        if VISUALIZE is not None:
            pygame.quit()
    plot_training(folder, n_envs=n_envs, start_step=start_step, window=REWARD_WINDOW)
    print(f"Saved {path}")
    return path


def get_render_callback(every: int, env: VecEnv) -> Any:
    pygame.init()
    screen = pygame.display.set_mode((600, 400))
    pygame.display.set_caption(f"LunarLander training — showing every {every} episodes")
    clock = pygame.time.Clock()
    episode = 1

    def render_training(_locals: dict[str, Any], _globals: dict[str, Any]) -> bool:
        nonlocal episode
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False  # Stop training and save the agent when the window closes.
        # SB3 resets finished environments before calling this callback.
        if cast(NDArray[np.bool_], _locals["dones"])[0]:
            episode += 1
            screen.fill((0, 0, 0))
            pygame.display.flip()
            pygame.display.set_caption(f"LunarLander training — episode {episode}")
        if episode % every == 0:
            frame = cast(NDArray[np.uint8], env.render())
            screen.blit(pygame.surfarray.make_surface(frame.swapaxes(0, 1)), (0, 0))
            pygame.display.flip()
            clock.tick(50)
        return True

    return render_training


def main() -> None:
    train()


if __name__ == "__main__":
    main()
