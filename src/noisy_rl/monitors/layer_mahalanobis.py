"""One Gaussian over one of two policy-network sites, fitted only on healthy episodes.

The concatenated actor and critic latents (latent_pi + latent_vf) are the strong
site: both trained representations react to a state becoming unusual, and the pair
flagged faults earlier than either alone. The action logits are the deliberately
weak control: only four decision-level values, which move too late to catch a
degrading sensor.
"""

from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from noisy_rl.agent import Agent, choose_action
from noisy_rl.faults import Observation, make_lander
from noisy_rl.monitor import Monitor, Prediction

SITE = "pi_vf"
SITES = ("pi_vf", "logits")
SITE_DESCRIPTIONS: dict[str, str] = {
    "pi_vf": "latent_pi + latent_vf",
    "logits": "action_net logits",
}
TRAIN_EPISODES = 100
CALIBRATION_EPISODES = 30
TRAIN_SEED = 10_000
CALIBRATION_SEED = 20_000
THRESHOLD_QUANTILE = 0.995
COVARIANCE_REGULARIZATION = 1e-3  # Ridge in standardized activation units.

type Matrix = NDArray[np.float64]


def healthy_episodes(agent: Agent, episodes: int, seed: int) -> list[Matrix]:
    """Healthy observations grouped by episode, so histories never cross a reset."""
    result: list[Matrix] = []
    env = make_lander()
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            current: list[Observation] = [observation.copy()]
            done = False
            while not done:
                action = choose_action(agent, observation)
                observation, _, terminated, truncated, _ = env.step(action)
                current.append(observation.copy())
                done = terminated or truncated
            result.append(np.asarray(current, dtype=np.float64))
    finally:
        env.close()
    return result


def healthy_observations(agent: Agent, episodes: int, seed: int) -> Matrix:
    return np.concatenate(healthy_episodes(agent, episodes, seed))


def site_tensor(agent: Agent | None, site: str, observations: Matrix) -> torch.Tensor:
    if agent is None:
        raise RuntimeError("Layer monitor has no agent; pass an agent to Monitor.load().")
    policy = agent.policy
    with torch.no_grad():
        tensor = torch.as_tensor(observations, dtype=torch.float32, device=policy.device)
        base = policy.extract_features(tensor)
        match site:
            case "pi_vf":
                latent_pi, latent_vf = policy.mlp_extractor(base)
                return torch.cat([latent_pi, latent_vf], dim=1)
            case "logits":
                latent_pi, _ = policy.mlp_extractor(base)
                return policy.action_net(latent_pi)
            case _:
                raise ValueError(f"Unknown site {site!r}.")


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


class LayerMahalanobisMonitor(Monitor):
    """Call train() or Monitor.load(folder, agent) before inference.

    The .npz stores the Gaussian but not the network weights, so a loaded monitor
    uses the PPO agent passed to the shared loader.
    Actions are deliberately unused; scores have no temporal memory.
    """

    name = "layer-mahalanobis"

    mean: Matrix
    scale: Matrix
    precision: Matrix
    threshold: float
    site: str
    prediction: Prediction
    agent: Agent | None

    def __init__(self, site: str = SITE) -> None:
        if site not in SITES:
            raise ValueError(f"Unknown site {site!r}; choose one of {SITES}.")
        self.site = site

    def features(self, observations: Matrix) -> Matrix:
        return site_tensor(self.agent, self.site, observations).cpu().numpy().astype(np.float64)

    def train(self, agent: Agent) -> None:
        self.agent = agent
        observations = healthy_observations(agent, TRAIN_EPISODES, TRAIN_SEED)
        calibration = healthy_observations(agent, CALIBRATION_EPISODES, CALIBRATION_SEED)
        self.fit(observations, calibration)

    def fit(self, observations: Matrix, calibration: Matrix) -> None:
        """Fit the Gaussian and threshold from healthy observations only."""
        training = self.features(observations)
        self.mean, self.scale, self.precision = fit_gaussian(training)
        calibrated = mahalanobis(self.features(calibration), self.mean, self.scale, self.precision)
        self.threshold = float(np.quantile(calibrated, THRESHOLD_QUANTILE))
        self.prediction = Prediction(0.0, False)

    def scores(self, observations: Matrix) -> Matrix:
        return mahalanobis(self.features(observations), self.mean, self.scale, self.precision)

    def reset(self, observation: Observation) -> Prediction:
        score = float(self.scores(np.asarray(observation, dtype=np.float64)[None, :])[0])
        self.prediction = Prediction(score, score > self.threshold)
        return self.prediction

    def step(self, action: int, observation: Observation) -> Prediction:
        return self.reset(observation)

    @property
    def settings(self) -> dict[str, object]:
        return {
            "site": self.site,
            "features": SITE_DESCRIPTIONS[self.site],
            "calibration_unit": "healthy_observation",
            "train_episodes": TRAIN_EPISODES,
            "calibration_episodes": CALIBRATION_EPISODES,
            "train_seed": TRAIN_SEED,
            "calibration_seed": CALIBRATION_SEED,
            "threshold_quantile": THRESHOLD_QUANTILE,
            "covariance_regularization": COVARIANCE_REGULARIZATION,
            "score": "Mahalanobis distance (square root of quadratic form)",
        }

    def _save(self, folder: Path) -> None:
        path = folder / "monitor.npz"
        np.savez(
            path,
            mean=self.mean,
            scale=self.scale,
            precision=self.precision,
            threshold=self.threshold,
            site=np.asarray(self.site),
        )

    @classmethod
    def _load(cls, folder: Path, agent: Agent | None = None) -> "LayerMahalanobisMonitor":
        path = folder / "monitor.npz"
        monitor = cls()
        with np.load(path, allow_pickle=False) as data:
            monitor.mean = cast(Matrix, data["mean"])
            monitor.scale = cast(Matrix, data["scale"])
            monitor.precision = cast(Matrix, data["precision"])
            monitor.threshold = float(data["threshold"])
            site = str(data["site"].item())
            if site not in SITES:
                raise ValueError(f"Saved monitor site {site!r} is retired; retrain it.")
            monitor.site = site
        monitor.prediction = Prediction(0.0, False)
        monitor.agent = agent
        return monitor
