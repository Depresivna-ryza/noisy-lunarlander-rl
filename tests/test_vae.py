"""Temporal alignment, healthy-only fitting, scoring, and VAE persistence."""

from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

import evaluate_monitor
import trajectories
import vae
from agent import Agent
from monitor import Monitor, Prediction
from trajectories import Trajectory
from vae import ConditionalVAE, VAEConfig, VAEMonitor


def fitted_monitor() -> VAEMonitor:
    monitor = VAEMonitor(VAEConfig(window_size=3, hidden_size=8, latent_size=2, batch_size=4))
    monitor.mean = torch.zeros(6)
    monitor.scale = torch.ones(6)
    monitor.threshold = 1.0
    # A zero decoder makes the expected reconstruction error easy to calculate.
    with torch.no_grad():
        for parameter in monitor.model.parameters():
            parameter.zero_()
    return monitor


def test_windows_align_connecting_actions_and_never_cross_episode_boundaries() -> None:
    monitor = fitted_monitor()
    first = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    second = first + 100
    observations, actions = monitor.windows(
        [(first, torch.tensor([0, 1, 2])), (second, torch.tensor([3, 2, 1]))]
    )
    torch.testing.assert_close(
        observations, torch.stack([first[:3], first[1:], second[:3], second[1:]])
    )
    torch.testing.assert_close(
        actions.argmax(dim=2), torch.tensor([[0, 1], [1, 2], [3, 2], [2, 1]])
    )
    assert actions.shape == (4, 2, 4)
    with pytest.raises(ValueError, match="No complete"):
        monitor.windows([(first[:2], torch.tensor([0]))])


def test_online_history_matches_offline_windows_and_reset_discards_history() -> None:
    monitor = fitted_monitor()
    observations = np.arange(40, dtype=np.float32).reshape(5, 8)
    observations[:, 6:] = 999  # Contacts must never enter the VAE.
    controls = [3, 0, 1, 2]
    assert monitor.reset(observations[0]) == Prediction(0.0, False)
    with patch.object(monitor, "scores", return_value=torch.tensor([2.0])) as score:
        assert monitor.step(controls[0], observations[1]) == Prediction(0.0, False)
        for index in range(2, 5):
            assert monitor.step(controls[index - 1], observations[index]).alarm
            window, actions = score.call_args.args
            torch.testing.assert_close(
                window[0], torch.tensor(observations[index - 2 : index + 1, :6])
            )
            assert actions[0].argmax(dim=1).tolist() == controls[index - 2 : index]
        monitor.reset(observations[0])
        assert monitor.step(0, observations[1]) == Prediction(0.0, False)
        assert score.call_count == 3


def test_scores_use_newest_standardized_observation_and_alarms_do_not_latch() -> None:
    monitor = fitted_monitor()
    observations = torch.ones(5, 3, 6)
    observations[:, :-1] = 100  # Errors in earlier readings must not affect the score.
    actions = torch.zeros(5, 2, 4)
    torch.testing.assert_close(monitor.scores(observations, actions), torch.ones(5))
    torch.testing.assert_close(
        monitor.scores(observations, actions), monitor.scores(observations, actions)
    )
    monitor.mean = torch.full((6,), 2.0)
    monitor.scale = torch.full((6,), 2.0)
    monitor.reset(np.full(8, 4, dtype=np.float32))
    assert not monitor.step(0, np.full(8, 4, dtype=np.float32)).alarm
    assert monitor.step(0, np.full(8, 4, dtype=np.float32)) == Prediction(1.0, False)
    assert monitor.step(0, np.full(8, 6, dtype=np.float32)) == Prediction(4.0, True)
    assert monitor.step(0, np.full(8, 2, dtype=np.float32)) == Prediction(0.0, False)


def test_collection_keeps_reset_terminal_and_connecting_actions() -> None:
    env = Mock()
    env.reset.return_value = (np.zeros(8, dtype=np.float32), {})
    env.step.side_effect = [
        (np.ones(8, dtype=np.float32), 0.0, False, False, {}),
        (np.full(8, 2, dtype=np.float32), 0.0, True, False, {}),
    ]
    with (
        patch.object(trajectories, "make_lander", return_value=env),
        patch.object(trajectories, "choose_action", side_effect=[2, 3]),
    ):
        episodes = trajectories.healthy_episodes(cast(Agent, Mock()), 1, 123)
    observations, actions = episodes[0]
    torch.testing.assert_close(observations[:, 0], torch.tensor([0.0, 1.0, 2.0]))
    assert observations.shape == (3, 8)
    torch.testing.assert_close(actions, torch.tensor([2, 3]))
    env.reset.assert_called_once_with(seed=123)
    env.close.assert_called_once()


def test_training_calibration_reproducibility_and_checkpoint(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(7)
    training: list[Trajectory] = [(torch.randn(12, 8, generator=generator), torch.arange(11) % 4)]
    training[0][0][:, 5] = 2.0  # Constant sensors must have a finite scale.
    calibration: list[Trajectory] = [(training[0][0] + 3, training[0][1])]
    config = VAEConfig(window_size=3, hidden_size=8, latent_size=2, epochs=2, batch_size=4)
    agent = cast(Agent, Mock())
    monitor = VAEMonitor(config)
    with patch.object(vae, "healthy_episodes", side_effect=[training, calibration]) as collect:
        monitor.train(agent)
    assert collect.call_args_list[0].args == (agent, config.train_episodes, config.train_seed)
    assert collect.call_args_list[1].args == (
        agent,
        config.calibration_episodes,
        config.calibration_seed,
    )
    torch.testing.assert_close(monitor.mean, training[0][0][:, :6].mean(dim=0))
    assert monitor.scale[5].item() == pytest.approx(1e-8)
    scores = monitor.scores(*monitor.windows(calibration))
    assert torch.isfinite(scores).all()
    assert monitor.threshold == scores.max().item()  # One calibration episode.
    with patch.object(vae, "healthy_episodes", side_effect=[training, calibration]):
        repeated = VAEMonitor(config)
        repeated.train(agent)
    torch.testing.assert_close(
        scores, repeated.scores(*repeated.windows(calibration)), rtol=0, atol=0
    )
    path = tmp_path / "monitor.pt"
    monitor.save(path)
    loaded = VAEMonitor.load(path)
    assert loaded.config == config
    assert loaded.threshold == monitor.threshold
    assert loaded.prediction == Prediction(0.0, False)
    assert not loaded.observations and not loaded.actions
    torch.testing.assert_close(scores, loaded.scores(*loaded.windows(calibration)), rtol=0, atol=0)
    protocol: Monitor = loaded
    observation = np.ones(8, dtype=np.float32)
    assert protocol.reset(observation) == monitor.reset(observation)
    for action in (0, 3, 1):
        assert protocol.step(action, observation) == monitor.step(action, observation)


def test_conditional_vae_uses_actions_and_is_deterministic_in_eval_mode() -> None:
    model = ConditionalVAE(VAEConfig(window_size=3, hidden_size=8, latent_size=2))
    model.eval()
    observations = torch.ones(1, 3, 6)
    actions = torch.zeros(1, 2, 4)
    first, _, _ = model(observations, actions)
    repeated, _, _ = model(observations, actions)
    changed, _, _ = model(observations, actions + 1)
    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert not torch.equal(first, changed)


@pytest.mark.parametrize("suffix", ["pt", "npz"])
def test_evaluate_saved_dispatches_both_checkpoint_formats(tmp_path: Path, suffix: str) -> None:
    folder = tmp_path / "monitor-20261208"
    folder.mkdir()
    checkpoint = folder / f"monitor.{suffix}"
    checkpoint.touch()
    loader = VAEMonitor if suffix == "pt" else evaluate_monitor.MahalanobisMonitor
    with (
        patch.object(evaluate_monitor.torch, "load", return_value={}),
        patch.object(loader, "load") as load,
        patch.object(evaluate_monitor, "load_agent"),
        patch.object(evaluate_monitor, "evaluate") as evaluate,
    ):
        evaluate_monitor.evaluate_saved(tmp_path / "agent.zip")
    load.assert_called_once_with(checkpoint)
    assert evaluate.call_args.args[0] is load.return_value


def test_calibration_weights_episodes_equally_and_includes_short_episodes() -> None:
    monitor = fitted_monitor()
    episodes: list[Trajectory] = [
        (torch.ones(3, 6), torch.zeros(2, dtype=torch.long)),
        (torch.full((20, 6), 2.0), torch.zeros(19, dtype=torch.long)),
        (torch.full((2, 6), 100.0), torch.zeros(1, dtype=torch.long)),
    ]
    # The zero decoder produces episode maxima of 1, 4, and 0, irrespective of length.
    monitor.reset(np.ones(8, dtype=np.float32))
    monitor.step(0, np.ones(8, dtype=np.float32))
    with patch.object(vae, "healthy_episodes", return_value=episodes):
        monitor.calibrate(cast(Agent, Mock()))
    expected = torch.quantile(torch.tensor([1.0, 4.0, 0.0]), monitor.config.threshold_quantile)
    assert monitor.threshold == expected.item()
    assert not monitor.observations and not monitor.actions
    assert monitor.prediction == Prediction(0.0, False)
