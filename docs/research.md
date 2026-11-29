# Minimal LunarLander baseline research

Research date: 2026-11-29. Scope: README tasks 1–3. Recommendations below are design judgments, not guarantees of training performance.

## Examples worth copying

- **Stable-Baselines3:** its official LunarLander example fits environment creation, training, save/load and evaluation in a short script. Use the library for the agent rather than implementing an algorithm. Its examples explicitly warn that demonstration hyperparameters may not solve the environment. [Official examples](https://stable-baselines3.readthedocs.io/en/master/guide/examples.html)
- **CleanRL:** places an algorithm variant in one standalone file, favoring readable execution flow over layers of abstraction; it explicitly is not intended as an importable modular library. Copy the direct script style, not its full algorithm implementation unless learning PPO internals is itself a requirement. [Official overview](https://docs.cleanrl.dev/)
- **RL Baselines3 Zoo:** supplies a concrete PPO LunarLander-v3 starting point: 1 million steps, 16 environments, MLP policy, rollout length 1024, batch size 64, gamma 0.999, GAE lambda 0.98, 4 epochs, entropy coefficient 0.01. Treat this as a starting budget, then verify actual performance; changing environment count changes optimization behavior. [Official configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)

## Recommended implementation

Use SB3 PPO with an MLP on CPU. PPO's documentation recommends CPU for non-CNN policies. DQN is a valid alternative and appears in the official LunarLander example, but choosing one algorithm keeps loading/configuration simple. [PPO documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html), [LunarLander example](https://stable-baselines3.readthedocs.io/en/master/guide/examples.html)

A flat layout is enough: `train.py`, `faults.py`, `evaluate.py`, `plot.py`, `config.py`, `tests/test_faults.py`, plus ignored `runs/`. Keep configuration in ordinary Python constants or a small dataclass; expose only common knobs (seed, model path, evaluation episodes) through argparse. Functions should perform concrete work; the sensor wrapper is the only custom class needed initially. This is a design recommendation drawn from the small SB3 example and CleanRL's explicit execution flow.

Persist the SB3 model with `model.save()` and restore using `PPO.load()` on the class. Save a small configuration/seed JSON beside it and evaluation CSV/PNG files for comparisons. Use separate evaluation seeds and `deterministic=True`; SB3 recommends separate evaluation environments and notes that RL varies across seeds. A single seed is adequate for building the baseline, but conclusions about robustness should use several independent evaluations. [Persistence example](https://stable-baselines3.readthedocs.io/en/master/guide/examples.html), [evaluation guidance](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html)

## Fault semantics that matter

LunarLander-v3 has eight observations: x, y, x velocity, y velocity, angle, angular velocity, and two leg-contact indicators. Apply faults only to indices 0–5. Explicitly set `continuous=False, enable_wind=False`. [Environment documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/)

A wrapper should own a global action-step counter, onset step, separate random generator, failed-sensor index and frozen value. `reset()` resets the simulator but preserves those fault fields; constructing a fresh wrapper begins a fresh degradation run. Count only calls to `step()`, not reset observations. This requires care because Gymnasium's ObservationWrapper calls `observation()` both on `reset()` and on `step()`. A small direct `gym.Wrapper` overriding reset and step makes that distinction obvious. [Wrapper implementation](https://gymnasium.farama.org/_modules/gymnasium/core/)

Recommended literal behavior: sample onset once per run; at onset noise standard deviation is zero; afterward sigma = growth_rate × elapsed action steps. Failure freezes the selected sensor's value once, including across episode boundaries. Use separate noise-only and failure-only experiments first. Do not clip Gaussian observations: clipping changes the requested fault; widen the first six observation-space bounds to infinity and retain float32. These are interpretations of the task and should be agreed before implementation. The observation-space update follows the Gymnasium wrapper contract. [Observation wrapper documentation](https://gymnasium.farama.org/api/wrappers/observation_wrappers/)

## Evaluation and success

Report mean return and fraction of episodes scoring at least 200, the environment's documented solution threshold. Also distinguish this from actual landing outcomes: the source ends episodes with terminal reward +100 for coming to rest, -100 for crash or leaving the viewport, and uses TimeLimit for truncation. `terminated` alone does not imply success. Terminal +100 is a practical rest/landing proxy, not proof of landing on the pad. Keep timeouts and crashes/out-of-bounds separate; avoid calling every low-return episode a crash. [Environment docs](https://gymnasium.farama.org/environments/box2d/lunar_lander/), [official source](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/lunar_lander.py)

For task 3 use (a) a fixed-sigma noise sweep to estimate tolerance, (b) each of the six forced failure sensors to rank sensitivity, and (c) a progressive cross-episode degradation run to fulfill the chronology in task 2. Reuse seed lists across conditions, but recognize that changed actions change subsequent trajectories. Repeated fault-onset/frozen-value trials are necessary before calling a sensor fatal: failure severity depends on when it freezes. This is an experimental design recommendation.

## Questions needing user input

1. Is a library agent acceptable, or must the RL algorithm itself be implemented?
2. Available CPU/time budget and whether training should run now or only be prepared.
3. What counts as reliable: return threshold, landing proxy, pad landing, and desired success fraction?
4. Should faults be separate or combined? Noise in existing observation units or scaled per sensor?
5. Random onset range; frozen value persists literally across episode resets?
6. Full fixed-noise sweep plus progressive run, or only the chronological minimum?
7. One trained agent initially or several training seeds? Evaluation episode budget?
8. Save/load for inference only or also resume training? Optional rendering/video, CSV plots and a few wrapper tests?
