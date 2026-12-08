"""One Gaussian over the six continuous sensors, fitted only on healthy episodes."""

from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from agent import Agent, choose_action
from faults import Observation, make_lander
from monitor import Monitor, Prediction

TRAIN_EPISODES = 100
CALIBRATION_EPISODES = 30
TRAIN_SEED = 10_000
CALIBRATION_SEED = 20_000
THRESHOLD_QUANTILE = 0.995
COVARIANCE_REGULARIZATION = 1e-3  # Ridge in standardized sensor units.

type Matrix = NDArray[np.float64]


def healthy_observations(agent: Agent, episodes: int, seed: int) -> Matrix:
    observations: list[Observation] = []
    env = make_lander()
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            observations.append(observation[:6].copy())
            done = False
            while not done:
                action = choose_action(agent, observation)
                observation, _, terminated, truncated, _ = env.step(action)
                observations.append(observation[:6].copy())
                done = terminated or truncated
    finally:
        env.close()
    return np.asarray(observations, dtype=np.float64)


class MahalanobisMonitor(Monitor):
    """Call train() or load() before inference. Actions are deliberately unused.

    reset/step retain the latest prediction, but scores have no temporal memory.
    Scores are Mahalanobis distances, not squared distances or probabilities.
    """

    mean: Matrix
    scale: Matrix
    precision: Matrix
    threshold: float
    prediction: Prediction

    def train(self, agent: Agent) -> None:
        training = healthy_observations(agent, TRAIN_EPISODES, TRAIN_SEED)
        self.mean = training.mean(axis=0)
        self.scale = np.maximum(training.std(axis=0), 1e-8)
        standardized = (training - self.mean) / self.scale
        covariance = np.cov(standardized, rowvar=False)
        self.precision = np.linalg.solve(
            covariance + COVARIANCE_REGULARIZATION * np.eye(6), np.eye(6)
        )
        calibration = healthy_observations(agent, CALIBRATION_EPISODES, CALIBRATION_SEED)
        self.threshold = float(np.quantile(self.scores(calibration), THRESHOLD_QUANTILE))
        self.prediction = Prediction(0.0, False)

    def scores(self, observations: Matrix) -> Matrix:
        difference = (observations - self.mean) / self.scale
        squared = np.sum((difference @ self.precision) * difference, axis=-1)
        return np.sqrt(np.maximum(squared, 0.0))

    def reset(self, observation: Observation) -> Prediction:
        score = float(self.scores(observation[:6].astype(np.float64)))
        self.prediction = Prediction(score, score > self.threshold)
        return self.prediction

    def step(self, action: int, observation: Observation) -> Prediction:
        return self.reset(observation)

    def save(self, path: Path) -> None:
        np.savez(
            path,
            mean=self.mean,
            scale=self.scale,
            precision=self.precision,
            threshold=self.threshold,
        )

    @classmethod
    def load(cls, path: Path) -> "MahalanobisMonitor":
        monitor = cls()
        with np.load(path, allow_pickle=False) as data:
            monitor.mean = cast(Matrix, data["mean"])
            monitor.scale = cast(Matrix, data["scale"])
            monitor.precision = cast(Matrix, data["precision"])
            monitor.threshold = float(data["threshold"])
        monitor.prediction = Prediction(0.0, False)
        return monitor
