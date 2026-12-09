"""Healthy-only conditional VAE over windows of continuous sensors and actions."""

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from agent import Agent, choose_action
from faults import Observation, make_lander
from monitor import Monitor, Prediction


@dataclass(frozen=True)
class VAEConfig:
    window_size: int = 16
    hidden_size: int = 128
    latent_size: int = 8
    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 1e-3
    kl_weight: float = 0.001
    train_episodes: int = 100
    calibration_episodes: int = 200
    train_seed: int = 10_000
    calibration_seed: int = 20_000
    model_seed: int = 42
    threshold_quantile: float = 0.95  # Quantile of healthy episode maxima.


type Trajectory = tuple[Tensor, Tensor]  # Observations [T, 6], connecting actions [T - 1].


def healthy_episodes(agent: Agent, episodes: int, seed: int) -> list[Trajectory]:
    trajectories: list[Trajectory] = []
    env = make_lander()
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            observations = [observation[:6].copy()]
            actions: list[int] = []
            done = False
            while not done:
                action = choose_action(agent, observation)
                observation, _, terminated, truncated, _ = env.step(action)
                actions.append(action)
                observations.append(observation[:6].copy())
                done = terminated or truncated
            trajectories.append(
                (torch.tensor(np.stack(observations)), torch.tensor(actions, dtype=torch.long))
            )
    finally:
        env.close()
    return trajectories


class ConditionalVAE(nn.Module):
    def __init__(self, config: VAEConfig) -> None:
        super().__init__()
        sensors = config.window_size * 6
        actions = (config.window_size - 1) * 4
        hidden = config.hidden_size
        self.encoder = nn.Sequential(
            nn.Linear(sensors + actions, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, config.latent_size)
        self.log_variance = nn.Linear(hidden, config.latent_size)
        self.decoder = nn.Sequential(
            nn.Linear(config.latent_size + actions, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, sensors),
        )

    def forward(self, observations: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        context = actions.flatten(start_dim=1)
        encoded = self.encoder(torch.cat((observations.flatten(start_dim=1), context), dim=1))
        mean = self.mean(encoded)
        log_variance = self.log_variance(encoded)
        latent = mean
        if self.training:
            latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        reconstruction = self.decoder(torch.cat((latent, context), dim=1))
        return reconstruction.reshape_as(observations), mean, log_variance


class Checkpoint(TypedDict):
    config: dict[str, Any]
    state_dict: dict[str, Tensor]
    mean: Tensor
    scale: Tensor
    threshold: float


class VAEMonitor(Monitor):
    """Train or load before use. The first window_size - 1 observations cannot alarm.

    The VAE reconstructs the complete window, conditioned on its connecting actions.
    Only the newest observation's standardized reconstruction error is scored.
    Inference uses the posterior mean; alarms are strict and do not latch.
    """

    mean: Tensor
    scale: Tensor
    threshold: float

    def __init__(self, config: VAEConfig = VAEConfig()) -> None:
        if config.window_size < 2:
            raise ValueError("window_size must be at least 2")
        self.config = config
        self.model = ConditionalVAE(config)
        self.observations: deque[Tensor] = deque(maxlen=config.window_size)
        self.actions: deque[int] = deque(maxlen=config.window_size - 1)
        self.prediction = Prediction(0.0, False)

    def windows(self, trajectories: list[Trajectory]) -> tuple[Tensor, Tensor]:
        """Build overlapping windows independently within each episode."""
        observations: list[Tensor] = []
        actions: list[Tensor] = []
        size = self.config.window_size
        for sensors, controls in trajectories:
            if len(sensors) < size:
                continue
            standardized = (sensors - self.mean) / self.scale
            one_hot = F.one_hot(controls, num_classes=4).float()
            # unfold appends the window dimension; transpose puts time before channels.
            observations.append(standardized.unfold(0, size, 1).transpose(1, 2))
            actions.append(one_hot.unfold(0, size - 1, 1).transpose(1, 2))
        if not observations:
            raise ValueError("No complete observation windows in the collected episodes")
        return torch.cat(observations), torch.cat(actions)

    def train(self, agent: Agent) -> None:
        config = self.config
        training = healthy_episodes(agent, config.train_episodes, config.train_seed)
        sensors = torch.cat([observations for observations, _ in training])
        self.mean = sensors.mean(dim=0)
        self.scale = sensors.std(dim=0, unbiased=False).clamp_min(1e-8)
        observations, actions = self.windows(training)
        # Seed initialization, shuffling, and reparameterization for reproducible fitting.
        torch.manual_seed(config.model_seed)  # pyright: ignore[reportUnknownMemberType]
        self.model = ConditionalVAE(config)
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        for epoch in range(config.epochs):
            total_loss = 0.0
            order = torch.randperm(len(observations))
            for start in range(0, len(observations), config.batch_size):
                indices = order[start : start + config.batch_size]
                batch = observations[indices]
                reconstruction, mean, log_variance = self.model(batch, actions[indices])
                reconstruction_loss = F.mse_loss(reconstruction, batch)
                kl_loss = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).mean()
                loss = reconstruction_loss + config.kl_weight * kl_loss
                optimizer.zero_grad()
                loss.backward()  # pyright: ignore[reportUnknownMemberType]
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                total_loss += loss.item() * len(indices)
            average_loss = total_loss / len(observations)
            print(
                f"VAE epoch {epoch + 1}/{config.epochs}: loss = {average_loss:.6f}",
                flush=True,
            )
        self.model.eval()
        self.calibrate(agent)

    def calibrate(self, agent: Agent) -> None:
        """Target episode false alarms using one maximum per healthy episode.

        Episodes shorter than a full window cannot alarm, so their maximum is zero.
        """
        config = self.config
        calibration = healthy_episodes(agent, config.calibration_episodes, config.calibration_seed)
        maxima = [
            self.scores(*self.windows([episode])).max()
            if len(episode[0]) >= config.window_size
            else torch.tensor(0.0)
            for episode in calibration
        ]
        self.threshold = torch.quantile(torch.stack(maxima), config.threshold_quantile).item()
        self.observations.clear()
        self.actions.clear()
        self.prediction = Prediction(0.0, False)

    @torch.inference_mode()
    def scores(self, observations: Tensor, actions: Tensor) -> Tensor:
        """Score standardized windows with one-hot connecting actions, in batches."""
        self.model.eval()
        scores: list[Tensor] = []
        for start in range(0, len(observations), self.config.batch_size):
            batch = observations[start : start + self.config.batch_size]
            controls = actions[start : start + self.config.batch_size]
            reconstruction, _, _ = self.model(batch, controls)
            scores.append((reconstruction[:, -1] - batch[:, -1]).square().mean(dim=1))
        return torch.cat(scores)

    def reset(self, observation: Observation) -> Prediction:
        self.observations.clear()
        self.actions.clear()
        self.observations.append(torch.tensor(observation[:6]))
        self.prediction = Prediction(0.0, False)
        return self.prediction

    def step(self, action: int, observation: Observation) -> Prediction:
        self.actions.append(action)
        self.observations.append(torch.tensor(observation[:6]))
        if len(self.observations) < self.config.window_size:
            self.prediction = Prediction(0.0, False)
        else:
            observations = (torch.stack(list(self.observations)) - self.mean) / self.scale
            actions = F.one_hot(torch.tensor(list(self.actions)), num_classes=4).float()
            score = self.scores(observations.unsqueeze(0), actions.unsqueeze(0)).item()
            self.prediction = Prediction(score, score > self.threshold)
        return self.prediction

    def save(self, path: Path) -> None:
        checkpoint: Checkpoint = {
            "config": asdict(self.config),
            "state_dict": self.model.state_dict(),
            "mean": self.mean,
            "scale": self.scale,
            "threshold": self.threshold,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: Path) -> "VAEMonitor":
        checkpoint = cast(Checkpoint, torch.load(path, map_location="cpu", weights_only=True))
        monitor = cls(VAEConfig(**checkpoint["config"]))
        monitor.model.load_state_dict(checkpoint["state_dict"])
        monitor.model.eval()
        monitor.mean = checkpoint["mean"]
        monitor.scale = checkpoint["scale"]
        monitor.threshold = checkpoint["threshold"]
        return monitor
