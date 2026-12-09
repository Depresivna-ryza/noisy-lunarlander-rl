"""Observation/action-only interface shared by runtime monitors."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol, cast

from agent import Agent
from faults import Observation


@dataclass(frozen=True)
class Prediction:
    score: float
    alarm: bool


class Monitor(Protocol):
    name: ClassVar[str]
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

    @property
    def settings(self) -> dict[str, object]:
        """Describe this monitor's training configuration and score."""
        ...

    def save(self, folder: Path) -> None:
        """Save a complete monitor run; implementations own the checkpoint format."""
        folder.mkdir(parents=True, exist_ok=True)
        self._save(folder)
        settings = {"monitor": self.name, "threshold": self.threshold, **self.settings}
        (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    @staticmethod
    def load(folder: Path, agent: Agent | None = None) -> "Monitor":
        """Instantiate the saved monitor using its recorded name."""
        # Import here because the implementations inherit this protocol.
        from delta_mahalanobis import DeltaMahalanobisMonitor
        from history_mahalanobis import HistoryMahalanobisMonitor
        from layer_mahalanobis import LayerMahalanobisMonitor
        from mahalanobis import MahalanobisMonitor
        from predictor import PredictorMonitor
        from vae import VAEMonitor

        monitors: dict[str, type[Monitor]] = {
            monitor.name: monitor
            for monitor in (
                MahalanobisMonitor,
                HistoryMahalanobisMonitor,
                DeltaMahalanobisMonitor,
                LayerMahalanobisMonitor,
                PredictorMonitor,
                VAEMonitor,
            )
        }
        settings = cast(dict[str, object], json.loads((folder / "settings.json").read_text()))
        name = settings["monitor"]
        if not isinstance(name, str) or name not in monitors:
            raise ValueError(f"Unknown monitor name: {name!r}")
        return monitors[name]._load(folder, agent)

    def _save(self, folder: Path) -> None: ...

    @classmethod
    def _load(cls, folder: Path, agent: Agent | None = None) -> "Monitor": ...


def latest_monitor(agent_folder: Path, name: str = "*") -> Path:
    """Find the newest timestamped monitor run beneath an agent folder."""
    candidates = [path.parent for path in agent_folder.glob(f"{name}/*/settings.json")]
    if not candidates:
        raise FileNotFoundError(f"No saved monitor found under {agent_folder}")
    return max(candidates, key=lambda folder: folder.name)
