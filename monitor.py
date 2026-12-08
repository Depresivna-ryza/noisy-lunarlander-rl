"""Observation/action-only interface shared by runtime monitors."""

from dataclasses import dataclass
from typing import Protocol

from agent import Agent
from faults import Observation


@dataclass(frozen=True)
class Prediction:
    score: float
    alarm: bool


class Monitor(Protocol):
    threshold: float
    prediction: Prediction

    def train(self, agent: Agent) -> None:
        """Fit and calibrate using healthy observations, without fault metadata."""
        ...

    def reset(self, observation: Observation) -> Prediction:
        """Start an episode and score its initial observation."""
        ...

    def step(self, action: int, observation: Observation) -> Prediction:
        """Score the observation received after taking action."""
        ...
