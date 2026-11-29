# The Sensors Are Getting Old

## Running the baseline

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync --locked
uv run python train.py
uv run python evaluate.py
uv run python plot.py
uv run python watch.py
```

Run these commands individually. Training does not launch evaluation or fault experiments.
Inspect the healthy evaluation and watch the agent before deciding whether to train more.
The default 100,000-step training is a short starting point, not a promise of reliable landings.
PPO rounds the requested budget up to a full rollout (number of environments × 512 steps).

Python 3.12 is pinned in `.python-version`. The lockfile includes CUDA 12.8 PyTorch for this
Linux/NVIDIA machine. `uv sync` installs the CUDA runtime libraries; a working NVIDIA driver
is required, but a separate CUDA toolkit installation is unnecessary. GPU installation follows
the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

Training uses `DEVICE = "cuda"` and prints the GPU name. LunarLander physics still runs on
the CPU; the neural network runs on the GPU. **Headless** means no animation window is opened.
`watch.py` opens that window. Evaluation uses CPU inference for its tiny single-observation
batches. PPO's small MLP may also train faster on CPU; change `DEVICE` manually if desired.

To **watch training live**, set `VISUALIZE: int | None = 10` in `train.py`, then run
`uv run python train.py`. It shows episodes 10, 20, 30, etc., rendering each selected episode
at animation speed. Use `1` to show every episode or `None` to disable visualization.
Episode numbering starts at 1 for each training run, including resumed runs.
Skipped episodes run without rendering; the window is blank between selected episodes.
The window remains responsive between frames; closing it stops training and saves the agent.
Visual training uses one environment and changes PPO's rollout batch size compared with
the default 16 environments. Set `VISUALIZE = None` for fast training without a window.
GPU training works in either mode.

## Files and configuration

Edit constants at the top of each script; there is no command-line argument parsing.

| File | Responsibility |
| --- | --- |
| `agent.py` | PPO construction, hyperparameters, loading, deterministic actions, model paths |
| `train.py` | Training budget, GPU, seed, number of environments, optional checkpoint |
| `faults.py` | LunarLander creation and persistent noise/frozen-sensor wrapper |
| `evaluate.py` | Healthy evaluation and optional fault comparisons; episode CSVs |
| `plot.py` | Individual healthy episode scores, or fault comparison/degradation plots |
| `watch.py` | Watch a saved agent in a window |
| `tests/test_faults.py` | Focused checks for timing, persistence, seeding, and observations |

Functions and concrete types keep the flow explicit. The only custom production class with
behavior is the fault wrapper. Algorithm-specific creation/loading lives in `agent.py`;
when swapping algorithms, update that file and the PPO settings recorded in `train.py`.
There is no agent framework or plugin registry. Errors propagate normally.

Training saves `runs/<timestamp>/agent.zip`, `settings.json`, `progress.csv`, and per-environment
episode logs. Evaluation saves a timestamped subfolder alongside its chosen agent, containing
`episodes.csv` and evaluation settings. Plotting adds `episodes.png`. `runs/` is gitignored.

By default training creates a fresh agent. To continue training, set `CHECKPOINT` in `train.py`
to a `Path` pointing at an existing `agent.zip`. `TOTAL_STEPS` is then an additional budget,
and the result goes into a new timestamped folder. This restores PPO and optimizer state;
it starts fresh simulator episodes rather than reproducing the exact interrupted trajectory.

Evaluation and watching load the latest saved training folder by default. Set their `MODEL`
constant to select another agent. The functions also accept a filename as a Python parameter:

```python
from pathlib import Path
from evaluate import evaluate
from train import train

evaluate(Path("runs/<timestamp>/agent.zip"))
train(Path("runs/<timestamp>/agent.zip"))
```

To plot an older evaluation, set `RESULTS` in `plot.py` or call `plot(path)` with its CSV path.
Fault evaluations produce four panels: constant-noise tolerance, frozen-sensor comparisons,
increasing noise over time, and one persistent sensor failure over time. Whiskers show
one standard deviation across episode returns, not confidence intervals. The frozen-sensor
comparison uses only episodes that started after fault onset; faint dots show individual
episodes. The two time-series panels have separate step axes and show one run each.

## Fault experiments

After inspecting healthy performance, set `RUN_FAULTS = True` in `evaluate.py` and rerun it.
It evaluates healthy observations, fixed noise levels, each of the six frozen sensors over
three onset trials, and progressive noise/failure across episodes. Counts and noise levels
are ordinary constants. This evaluates one trained agent, not multiple training seeds.

Noise affects only the first six observations, using the same standard deviation in their
existing units. It is not clipped. In progressive runs, standard deviation is zero at onset,
then `GROWTH_RATE * (global_steps - onset)`. Use the fixed-noise sweep to tune `GROWTH_RATE`
manually so useful performance persists for a while after onset; the default is provisional.

Onset is sampled once, uniformly from `ONSET_RANGE` inclusive, in global action steps.
The fault counter and exact frozen sensor value survive episode resets. A fresh wrapper starts
a new experiment. Normal failure runs choose a sensor randomly; controlled comparisons force
each sensor in turn. Fixed-noise sweeps deliberately start at step zero with a constant sigma
to measure tolerance independently of the progressive scenario. Neither fault changes rewards
or the two leg-contact observations.

Evaluation reuses environment seed lists across conditions, uses deterministic actions, and
reports returns, score ≥200 counts, and rest counts. CSVs also distinguish crash/outside and
timeouts, and record onset, sensor, global steps, and sigma. Rest is a proxy for landing, not
proof of being on the pad. There is no automatic reliability gate. Repeated onset trials are
exploratory: a sensor's importance can depend on the value and moment at which it freezes.
With faults persisting across episodes, later episodes in a trial are not independent samples.

## Development and editors

```bash
uv run ruff check .
uv run ruff format --check .
uv run basedpyright
uv run pytest
```

Use `uv run ruff check --fix .` and `uv run ruff format .` to apply fixes. Ruff handles
formatting, imports, common bugs, and modern Python syntax. Basedpyright uses **strict** mode
for production code and tests, with `.venv` and Python 3.12 configured in `pyproject.toml`.
Localized type-check suppressions accommodate incomplete third-party method annotations;
project type checks remain strict. No hooks or CI are required to run these checks.

All packages, including development tools, are in the single `project.dependencies` list.
`.python-version` is optional, but kept so uv selects Python 3.12 consistently; the
`requires-python` field only specifies a minimum version. Editor-specific configuration
folders are unnecessary and are not included.

**VS Code:** open this folder and install Python (`ms-python.python`), Basedpyright
(`detachhead.basedpyright`), and Ruff (`charliermarsh.ruff`). Disable Pylance for this workspace if it is
installed, to avoid two competing type-checking servers. Run **Python: Select Interpreter**
and choose `.venv/bin/python`. In your editor's user settings, select Ruff as the Python
default formatter and enable Format On Save. Basedpyright reads the shared strict configuration. See the
[Ruff editor setup](https://docs.astral.sh/ruff/editors/setup/) and
[Basedpyright editor guide](https://docs.basedpyright.com/latest/installation/ides/).

**Zed:** open this folder and select `.venv/bin/python` in the toolchain selector if it is
not detected. Zed uses Basedpyright and Ruff by default, with formatting on save.
Zed uses the language-server binaries from the selected virtual environment.
Both language servers are built into Zed's Python integration; no separate Python extension
is needed. Basedpyright reads the same strict configuration used by the CLI. See
[Zed's Python guide](https://zed.dev/docs/languages/python).

The initial research and source examples are in [docs/research.md](docs/research.md).
The decisions above supersede the alternatives discussed in that research note.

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

The fault starts at a random point in time and continues over all following
episodes. Choose the growth rate of the noise such that the agent still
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
