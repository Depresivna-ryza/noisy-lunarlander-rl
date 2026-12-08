"""Mahalanobis distance on a window of the last WINDOW observations.

This is the observation-only Mahalanobis monitor with history: the feature stacks
the last WINDOW six-sensor observations in time order. The joint Gaussian models
how the sensors normally move together, so a frozen sensor that disagrees with the
others, or a noisy sensor's inflated step-to-step change, becomes an unusual
window rather than just an unusual single state.
"""

from collections import deque
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from agent import Agent, choose_action
from faults import Observation, make_lander
from mahalanobis import (
    CALIBRATION_EPISODES,
    CALIBRATION_SEED,
    COVARIANCE_REGULARIZATION,
    THRESHOLD_QUANTILE,
    TRAIN_EPISODES,
    TRAIN_SEED,
)
from monitor import Monitor, Prediction

WINDOW = 2

type Matrix = NDArray[np.float64]


def healthy_episodes(agent: Agent, episodes: int, seed: int) -> list[Matrix]:
    """Healthy six-sensor observations grouped by episode."""
    result: list[Matrix] = []
    env = make_lander()
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            current: list[Observation] = [observation[:6].copy()]
            done = False
            while not done:
                action = choose_action(agent, observation)
                observation, _, terminated, truncated, _ = env.step(action)
                current.append(observation[:6].copy())
                done = terminated or truncated
            result.append(np.asarray(current, dtype=np.float64))
    finally:
        env.close()
    return result


def fit_gaussian(training: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    mean = training.mean(axis=0)
    scale = np.maximum(training.std(axis=0), 1e-8)
    standardized = (training - mean) / scale
    covariance = np.cov(standardized, rowvar=False)
    dimensions = training.shape[1]
    precision = np.linalg.solve(
        covariance + COVARIANCE_REGULARIZATION * np.eye(dimensions), np.eye(dimensions)
    )
    return mean, scale, precision


def mahalanobis(features: Matrix, mean: Matrix, scale: Matrix, precision: Matrix) -> Matrix:
    difference = (features - mean) / scale
    squared = np.sum((difference @ precision) * difference, axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


class HistoryMahalanobisMonitor(Monitor):
    """Mahalanobis distance on the last WINDOW six-sensor observations.

    reset() has no history yet, and the first WINDOW - 1 steps stay unscored, so
    their prediction is score 0 without an alarm. Scores are distances, not
    squared distances or probabilities.
    """

    mean: Matrix
    scale: Matrix
    precision: Matrix
    threshold: float
    window: int
    prediction: Prediction
    buffer: deque[Matrix]

    def __init__(self, window: int = WINDOW) -> None:
        if window < 2:
            raise ValueError("window must be at least 2.")
        self.window = window

    def windows(self, episodes: list[Matrix]) -> Matrix:
        """All within-episode windows of WINDOW consecutive observations."""
        blocks: list[Matrix] = []
        for observations in episodes:
            count = len(observations) - self.window + 1
            if count <= 0:
                continue
            blocks.append(
                np.concatenate(
                    [observations[index : index + count] for index in range(self.window)],
                    axis=1,
                )
            )
        return np.concatenate(blocks)

    def train(self, agent: Agent) -> None:
        training = self.windows(healthy_episodes(agent, TRAIN_EPISODES, TRAIN_SEED))
        calibration = self.windows(healthy_episodes(agent, CALIBRATION_EPISODES, CALIBRATION_SEED))
        self.fit(training, calibration)

    def fit(self, training: Matrix, calibration: Matrix) -> None:
        """Fit the Gaussian and threshold from healthy feature windows only."""
        self.mean, self.scale, self.precision = fit_gaussian(training)
        calibrated = mahalanobis(calibration, self.mean, self.scale, self.precision)
        self.threshold = float(np.quantile(calibrated, THRESHOLD_QUANTILE))
        self.prediction = Prediction(0.0, False)

    def reset(self, observation: Observation) -> Prediction:
        self.buffer = deque([np.asarray(observation[:6], dtype=np.float64)], maxlen=self.window)
        self.prediction = Prediction(0.0, False)
        return self.prediction

    def step(self, action: int, observation: Observation) -> Prediction:
        self.buffer.append(np.asarray(observation[:6], dtype=np.float64))
        if len(self.buffer) < self.window:
            self.prediction = Prediction(0.0, False)
            return self.prediction
        feature = np.concatenate(list(self.buffer))
        score = float(mahalanobis(feature[None, :], self.mean, self.scale, self.precision)[0])
        self.prediction = Prediction(score, score > self.threshold)
        return self.prediction

    def save(self, path: Path) -> None:
        np.savez(
            path,
            mean=self.mean,
            scale=self.scale,
            precision=self.precision,
            threshold=self.threshold,
            window=self.window,
        )

    @classmethod
    def load(cls, path: Path) -> "HistoryMahalanobisMonitor":
        monitor = cls()
        with np.load(path, allow_pickle=False) as data:
            monitor.mean = cast(Matrix, data["mean"])
            monitor.scale = cast(Matrix, data["scale"])
            monitor.precision = cast(Matrix, data["precision"])
            monitor.threshold = float(data["threshold"])
            monitor.window = int(data["window"])
        monitor.prediction = Prediction(0.0, False)
        return monitor
