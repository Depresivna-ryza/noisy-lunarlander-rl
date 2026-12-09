"""Sensor faults progress within an episode and restart on every reset."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, cast

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

type Observation = NDArray[np.float32]
type Lander = gym.Env[Observation, int]
type Fault = Literal["healthy", "noise", "failure"]
type Outcome = Literal["landed", "crash_or_outside", "timeout"]

SENSORS = ("x", "y", "vx", "vy", "angle", "angular_velocity")
PINK_NOISE_DECAY = 0.95
LANDING_REWARD = 100.0


@dataclass(frozen=True)
class OutcomeSummary:
    landed: int
    crashed: int
    timed_out: int

    @property
    def counts(self) -> tuple[int, int, int]:
        return self.landed, self.crashed, self.timed_out

    @property
    def rates(self) -> tuple[float, float, float]:
        total = sum(self.counts)
        return self.landed / total, self.crashed / total, self.timed_out / total

    @property
    def landing_rate(self) -> float:
        return self.rates[0]


def summarize_outcomes(outcomes: Iterable[str]) -> OutcomeSummary:
    counts = {"landed": 0, "crash_or_outside": 0, "timeout": 0}
    for outcome in outcomes:
        # Older evaluation CSVs called a rewarded landing "rest".
        counts["landed" if outcome == "rest" else outcome] += 1
    if not sum(counts.values()):
        raise ValueError("Cannot summarize outcomes without completed episodes")
    return OutcomeSummary(counts["landed"], counts["crash_or_outside"], counts["timeout"])


class EpisodeOutcome(gym.Wrapper[Observation, int, Observation, int]):
    """Record reward-based landing success, with precedence over terminal flags."""

    def __init__(self, env: Lander) -> None:
        super().__init__(env)
        self.landed = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        self.landed = False
        return self.env.reset(seed=seed, options=options)

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        self.landed |= reward == LANDING_REWARD
        if terminated or truncated:
            outcome: Outcome = (
                "landed" if self.landed else "crash_or_outside" if terminated else "timeout"
            )
            info = dict(info, outcome=outcome, is_success=self.landed)
        return observation, reward, terminated, truncated, info


def make_lander(render_mode: str | None = None) -> Lander:
    return EpisodeOutcome(
        cast(
            Lander,
            gym.make(
                "LunarLander-v3",
                continuous=False,
                enable_wind=False,
                render_mode=render_mode,
            ),
        )
    )


class SensorFault(gym.Wrapper[Observation, int, Observation, int]):
    def __init__(
        self,
        env: Lander,
        mode: Fault,
        seed: int = 0,
        onset_range: tuple[int, int] = (0, 1000),
        growth_rate: float = 0.00001,
        fixed_sigma: float | None = None,
        sensor: int | None = None,
        pink_noise: bool = False,
    ) -> None:
        super().__init__(env if isinstance(env, EpisodeOutcome) else EpisodeOutcome(env))
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.onset_range = onset_range
        self.forced_sensor = sensor
        self.pink_noise = pink_noise
        self.onset = 0
        self.sensor = 0 if sensor is None else sensor
        self.growth_rate = growth_rate
        self.fixed_sigma = fixed_sigma
        self.steps = 0
        self.frozen_value: float | None = None
        self.pink_state = np.zeros(6, dtype=np.float64)
        # Gaussian noise is unbounded; the two leg-contact observations stay intact.
        space = cast(gym.spaces.Box, env.observation_space)
        low, high = space.low.copy(), space.high.copy()
        low[:6], high[:6] = -np.inf, np.inf
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)

    @property
    def sigma(self) -> float:
        if self.mode != "noise" or self.steps < self.onset:
            return 0.0
        if self.fixed_sigma is not None:
            return self.fixed_sigma
        return self.growth_rate * (self.steps - self.onset)

    def degrade(self, observation: Observation) -> Observation:
        result = observation.copy()
        if self.steps < self.onset:
            return result
        if self.mode == "noise":
            if self.pink_noise:
                result[:6] += (self.pink_state * self.sigma).astype(np.float32)
                white = self.rng.normal(0, 1, size=6)
                self.pink_state = (
                    PINK_NOISE_DECAY * self.pink_state + np.sqrt(1.0 - PINK_NOISE_DECAY**2) * white
                )
            else:
                result[:6] += self.rng.normal(0, self.sigma, size=6).astype(np.float32)
        elif self.mode == "failure":
            if self.frozen_value is None:
                self.frozen_value = float(result[self.sensor])
            result[self.sensor] = self.frozen_value
        return result

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.frozen_value = None
        self.pink_state = (
            self.rng.normal(0, 1, size=6).astype(np.float64)
            if self.pink_noise
            else np.zeros(6, dtype=np.float64)
        )
        self.onset = int(self.rng.integers(self.onset_range[0], self.onset_range[1] + 1))
        self.sensor = (
            int(self.rng.integers(len(SENSORS)))
            if self.forced_sensor is None
            else self.forced_sensor
        )
        return self.degrade(observation), info

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        return self.degrade(observation), float(reward), terminated, truncated, info
