# The Sensors Are Getting Old

## Running the baseline

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync --locked
uv run train
uv run evaluate
uv run plot
uv run watch
```

Run these commands individually. Training does not launch evaluation or fault experiments.


## Monitors

For monitors, run:

```bash
uv sync --locked
uv run train-monitor mahalanobis
uv run evaluate-monitor
uv run train-monitor predictor
uv run evaluate-monitor
uv run train-monitor delta-mahalanobis
uv run evaluate-monitor
uv run identify-sensors
```

Run each monitor's training and evaluation consecutively: `evaluate-monitor` defaults
to the latest saved monitor. To reuse a particular saved monitor, pass its folder as
`uv run evaluate-monitor runs/<run_id>/<monitor>/<timestamp>`.
`identify-sensors` selects the latest Predictor for the latest agent.

## Plots

Inspect generated files by `uv run plot`  and `uv run evaluate-monitor` in the `runs/<run_id>` directory.

Namely, look at:

* `runs/<run_id>/training.png` for the training plot
* `runs/<run_id>/evaluation-<timestamp>/*.png` for evaluation of the agent
* `runs/<run_id>/<monitor>/<timestamp>/evaluation-*/*.png` for evaluation of the monitors


## Project notebook

[showcase.ipynb](showcase.ipynb) follows the workflow above with `uv run ...` cells.
Training has separate cells
you can skip to use saved runs. 


Launch it from the repository root:

```bash
uv run --group notebook jupyter lab showcase.ipynb
```

## Weights & Biases

Training logs PPO metrics (episode returns, losses, and throughput) to W&B, records the
run settings, and uploads the final `agent.zip` and `settings.json` as a model artifact.

Authenticate once, then train:

```bash
uv run wandb login
uv run train
```

## Development and editors

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
uv run pytest
```

## Original assignment

Your company sells the autopilot of a lunar lander. It is an RL agent, it was
trained in the simulator, and it lands perfectly. The moon is not the simulator,
though. It is dusty and cold, the sensors do not get any younger, and nobody
comes by to replace them. One day the lander will miss the landing pad. You
are asked to build a monitor that raises an alarm before that day.
Environment: LunarLander-v3 from Gymnasium with discrete actions
and without wind. You need to install Box2D for it (pip install swig
"gymnasium[box2d]").

1. Train an RL agent that lands reliably.

2. Write a wrapper that makes the sensors worse over time. The agent only
sees the degraded observations. The first six observations (position, velocity, angle and angular velocity) are the sensors we care about. Implement
the following two faults:

 * Noise: Gaussian noise is added to all six sensors. Its standard deviation is zero when the fault starts and then grows linearly with the
number of steps.
 * Failure: one of the six sensors, chosen at random, freezes at its current
value and never changes again.

The fault starts at a random point within an episode and continues over all following
steps of that episode. Faults reset at the start of every episode. Choose the growth rate of the noise such that the agent still
lands for a while before it starts to crash.

3. Find out what the faults do to your agent. How much noise can it take?
Which sensor can it live without, and which one is fatal?

4. Build at least two different monitors. A monitor sees only what the agent
sees, i.e. the degraded observations and the chosen actions. It does not
see the true state, the reward, or when the fault started. It does not know
when the fault occurred; not even during training. Furthermore, at least
one monitor needs to be trained without any faulty data in the training
process.

5. Evaluate your monitors: how many false alarms are there on healthy sensors? How long does it take until the alarm is raised? And, most importantly, is the alarm raised before the lander starts to crash?

6. In case of a failure, can your monitor also tell which sensor is broken?

7. Discuss: which fault was the hardest to detect and why? Where do you
set the threshold for the alarm, given that a false alarm aborts a landing
and a missed one ends it? What does your monitor assume about the
environment, and would it still work with wind?
