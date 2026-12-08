"""Healthy-only next-observation prediction from observation/action histories."""

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from agent import Agent
from faults import Observation
from monitor import Monitor, Prediction
from trajectories import Trajectory, healthy_episodes


@dataclass(frozen=True)
class PredictorConfig:
    window_size: int = 16
    hidden_size: int = 128
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-3
    train_episodes: int = 100
    calibration_episodes: int = 200
    train_seed: int = 10_000
    calibration_seed: int = 20_000
    model_seed: int = 42
    threshold_quantile: float = 0.80  # Quantile of healthy episode maxima.


class NextObservationPredictor(nn.Module):
    def __init__(self, config: PredictorConfig) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.window_size * (8 + 4), config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, 8),
        )

    def forward(self, observations: Tensor, actions: Tensor) -> Tensor:
        inputs = torch.cat((observations.flatten(start_dim=1), actions.flatten(start_dim=1)), dim=1)
        return self.network(inputs)


class Checkpoint(TypedDict):
    monitor: str
    config: dict[str, Any]
    state_dict: dict[str, Tensor]
    mean: Tensor
    scale: Tensor
    threshold: float


class PredictorMonitor(Monitor):
    """Predict all eight readings using only preceding observations and chosen actions.

    A window of W observations and W actions predicts the observation after action W.
    The first W - 1 action steps cannot alarm. Received observations always enter
    history, including after alarms; predictions never replace received readings.
    """

    mean: Tensor
    scale: Tensor
    threshold: float

    def __init__(self, config: PredictorConfig = PredictorConfig()) -> None:
        if config.window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.config = config
        self.model = NextObservationPredictor(config)
        self.observations: deque[Tensor] = deque(maxlen=config.window_size)
        self.actions: deque[int] = deque(maxlen=config.window_size)
        self.prediction = Prediction(0.0, False)

    def windows(self, trajectories: list[Trajectory]) -> tuple[Tensor, Tensor, Tensor]:
        """Return standardized histories, one-hot actions, and separate next targets."""
        observations: list[Tensor] = []
        actions: list[Tensor] = []
        targets: list[Tensor] = []
        size = self.config.window_size
        for sensors, controls in trajectories:
            if len(sensors) <= size:
                continue
            standardized = (sensors - self.mean) / self.scale
            one_hot = F.one_hot(controls, num_classes=4).float()
            observations.append(standardized[:-1].unfold(0, size, 1).transpose(1, 2))
            actions.append(one_hot.unfold(0, size, 1).transpose(1, 2))
            targets.append(standardized[size:])
        if not observations:
            raise ValueError("No complete prediction windows in the collected episodes")
        return torch.cat(observations), torch.cat(actions), torch.cat(targets)

    def train(self, agent: Agent) -> None:
        config = self.config
        training = healthy_episodes(agent, config.train_episodes, config.train_seed)
        sensors = torch.cat([observations for observations, _ in training])
        self.mean = sensors.mean(dim=0)
        self.scale = sensors.std(dim=0, unbiased=False).clamp_min(1e-8)
        observations, actions, targets = self.windows(training)
        torch.manual_seed(config.model_seed)  # pyright: ignore[reportUnknownMemberType]
        self.model = NextObservationPredictor(config)
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        for epoch in range(config.epochs):
            total_loss = 0.0
            order = torch.randperm(len(observations))
            for start in range(0, len(observations), config.batch_size):
                indices = order[start : start + config.batch_size]
                predicted = self.model(observations[indices], actions[indices])
                loss = F.mse_loss(predicted, targets[indices])
                optimizer.zero_grad()
                loss.backward()  # pyright: ignore[reportUnknownMemberType]
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                total_loss += loss.item() * len(indices)
            print(
                f"Predictor epoch {epoch + 1}/{config.epochs}: "
                f"loss = {total_loss / len(observations):.6f}",
                flush=True,
            )
        self.model.eval()
        self.calibrate(agent)

    def calibrate(self, agent: Agent) -> None:
        """Calibrate on held-out healthy episode maxima, including zero for short episodes."""
        config = self.config
        calibration = healthy_episodes(agent, config.calibration_episodes, config.calibration_seed)
        maxima = [
            self.scores(*self.windows([episode])).max()
            if len(episode[0]) > config.window_size
            else torch.tensor(0.0)
            for episode in calibration
        ]
        self.threshold = torch.quantile(torch.stack(maxima), config.threshold_quantile).item()
        self.observations.clear()
        self.actions.clear()
        self.prediction = Prediction(0.0, False)

    @torch.inference_mode()
    def scores(self, observations: Tensor, actions: Tensor, targets: Tensor) -> Tensor:
        """Mean squared standardized prediction error across all eight readings."""
        self.model.eval()
        scores: list[Tensor] = []
        for start in range(0, len(observations), self.config.batch_size):
            end = start + self.config.batch_size
            predicted = self.model(observations[start:end], actions[start:end])
            scores.append((predicted - targets[start:end]).square().mean(dim=1))
        return torch.cat(scores)

    def reset(self, observation: Observation) -> Prediction:
        self.observations.clear()
        self.actions.clear()
        self.observations.append(torch.tensor(observation))
        self.prediction = Prediction(0.0, False)
        return self.prediction

    def step(self, action: int, observation: Observation) -> Prediction:
        self.actions.append(action)
        target = torch.tensor(observation)
        if len(self.actions) < self.config.window_size:
            self.prediction = Prediction(0.0, False)
        else:
            # Score before appending the received observation so it cannot leak into input.
            history = (torch.stack(list(self.observations)) - self.mean) / self.scale
            actions = F.one_hot(torch.tensor(list(self.actions)), num_classes=4).float()
            standardized_target = (target - self.mean) / self.scale
            score = self.scores(
                history.unsqueeze(0), actions.unsqueeze(0), standardized_target.unsqueeze(0)
            ).item()
            self.prediction = Prediction(score, score > self.threshold)
        self.observations.append(target)
        return self.prediction

    def save(self, path: Path) -> None:
        checkpoint: Checkpoint = {
            "monitor": "predictor",
            "config": asdict(self.config),
            "state_dict": self.model.state_dict(),
            "mean": self.mean,
            "scale": self.scale,
            "threshold": self.threshold,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: Path) -> "PredictorMonitor":
        checkpoint = cast(Checkpoint, torch.load(path, map_location="cpu", weights_only=True))
        monitor = cls(PredictorConfig(**checkpoint["config"]))
        monitor.model.load_state_dict(checkpoint["state_dict"])
        monitor.model.eval()
        monitor.mean = checkpoint["mean"]
        monitor.scale = checkpoint["scale"]
        monitor.threshold = checkpoint["threshold"]
        return monitor
