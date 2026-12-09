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
Inspect the healthy results and watch the agent before deciding whether to train more.
The default 100,000-step training is a short starting point, not a promise of reliable landings.
PPO rounds the requested budget up to a full rollout (number of environments × 512 steps).

Python 3.12 is pinned in `.python-version`. The lockfile includes CUDA 12.8 PyTorch for this
Linux/NVIDIA machine. `uv sync` installs the CUDA runtime libraries; a working NVIDIA driver
is required, but a separate CUDA toolkit installation is unnecessary. GPU installation follows
the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

Training uses `DEVICE = "cuda"` and prints the GPU name. LunarLander physics still runs on
the CPU; the neural network runs on the GPU. **Headless** means no animation window is opened.
`src/noisy_rl/watch.py` opens that window. Evaluation uses CPU inference for its tiny single-observation
batches. PPO's small MLP may also train faster on CPU; change `DEVICE` manually if desired.

To **watch training live**, set `VISUALIZE: int | None = 10` in `src/noisy_rl/train.py`, then run
`uv run train`. It shows episodes 10, 20, 30, etc., rendering each selected episode
at animation speed. Use `1` to show every episode or `None` to disable visualization.
Episode numbering starts at 1 for each training run, including resumed runs.
Skipped episodes run without rendering; the window is blank between selected episodes.
The window remains responsive between frames; closing it stops training and saves the agent.
Visual training uses one environment and changes PPO's rollout batch size compared with
the default 16 environments. Set `VISUALIZE = None` for fast training without a window.
GPU training works in either mode.

## Project notebook

[showcase.ipynb](showcase.ipynb) follows the seven assignment tasks, runs the existing
workflows, and displays their plots. Training has separate cells you can skip to use
saved runs. Launch it from the repository root:

```bash
uv run --group notebook jupyter lab showcase.ipynb
```

## Runtime monitors

After saving an agent, run these separately:

```bash
uv run train-monitor
uv run evaluate-monitor

# Or select a monitor type and a saved run explicitly:
uv run train-monitor history-mahalanobis
uv run evaluate-monitor runs/<agent-timestamp>/history-mahalanobis/<monitor-timestamp>
```

Both commands take one optional positional argument. Training accepts `mahalanobis`,
`history-mahalanobis`, `delta-mahalanobis`, `layer-mahalanobis`, `predictor`, or `vae`,
using that implementation's default configuration. Evaluation accepts a saved monitor
run folder. Use `--help` for usage. Omit the arguments to use the configured training
monitor or the latest saved monitor for evaluation.

Monitor evaluation saves `summary_sensor.png` beside `summary.png`: six panels compare
detection metrics for each frozen sensor, using the same healthy baseline in every panel.

`src/noisy_rl/train_monitor.py` uses `MONITOR = PredictorMonitor()` by default. Replace it with
`MahalanobisMonitor()`, `HistoryMahalanobisMonitor(window=2)`,
`DeltaMahalanobisMonitor(window=15)`, `LayerMahalanobisMonitor(site="pi_vf")`, or
`VAEMonitor()`, importing the class from its module. All six train using only healthy
episodes from the saved agent. Pass a configuration to the neural monitor's constructor,
for example `PredictorMonitor(PredictorConfig(score_window=16))`.

`MODEL` selects an agent; `None` uses the latest training folder. Monitor runs are saved
under `runs/<agent-timestamp>/<monitor-name>/<monitor-timestamp>/`, containing
`settings.json` and a checkpoint. Evaluation loads the latest monitor across all types
under that agent, or the run folder specified by `MONITOR`. The Python functions also
accept these selections directly:

```python
from pathlib import Path
from noisy_rl.evaluate_monitor import evaluate_saved
from noisy_rl.monitors.history_mahalanobis import HistoryMahalanobisMonitor
from noisy_rl.train_monitor import train

agent = Path("runs/<agent-timestamp>/agent.zip")
folder = train(agent, HistoryMahalanobisMonitor(window=5))
evaluate_saved(agent, folder)
```

`Monitor.load(folder, agent)` reads the monitor name from `settings.json` and instantiates
the correct implementation. Each monitor owns its checkpoint format and training settings;
the scripts do not inspect file extensions. The layer monitor uses the supplied agent's
network to score observations. Old monitor formats are unsupported; retrain them.

`src/noisy_rl/monitors/predictor.py` contains a deterministic next-observation predictor. A two-layer MLP (128 ReLU units per layer)
takes 16 past observations, including both leg-contact flags, and 16 one-hot actions.
The last action leads to the target observation, which never enters its own prediction
input. The output is all eight next-observation readings. Training minimizes standardized
MSE. Each channel's prediction error is divided by its healthy training error RMS before
computing the mean squared error across all eight features. This keeps hard-to-predict
channels from dominating the score. The alarm score is a causal average over the latest
32 prediction errors (`score_window`), so brief healthy spikes have less influence on the
threshold than sustained errors. Missing scores at episode start count as zero.
Observation normalization and error scales use healthy training data, with a minimum
scale of 1e-8 for constant features. The initial observation and first 15 action steps have score zero;
the first prediction is scored after action 16. History resets each episode. Received
observations always enter subsequent history, even after an alarm. Sustained faults may
become predictable and stop raising alarms; detection performance requires evaluation.

`src/noisy_rl/monitors/vae.py` contains the complete VAE monitor, including collection, fitting, calibration,
and checkpoint persistence. Configure it with `VAEMonitor(VAEConfig(...))`.
The conditional VAE reconstructs windows of 16 observations of the six continuous sensors,
conditioned on the 15 connecting one-hot actions. Leg contacts are excluded. Its score is
the newest observation's standardized reconstruction MSE, using the latent posterior mean
for deterministic inference. The first 15 observations after reset have score zero and
cannot raise an alarm. History never crosses episode boundaries.

Normalization and network weights use 100 healthy training episodes. A separate 200 healthy
episodes set the threshold at the 95th percentile of episode maximum scores. Each episode
contributes one maximum regardless of its length. This targets a 5% healthy episode alarm
rate; the rate on unseen episodes is an estimate, not a guarantee. Temporal-monitor
calibration episodes without a complete input and scoring target contribute a maximum
of zero because they cannot alarm.
Alarms use strict `score > threshold` without latching. Temporal context may help detect frozen sensors;
detection quality must be measured rather than assumed.

Monitor checkpoints, settings, evaluation CSVs, and plots stay under `runs/`.
Predictor and VAE checkpoints use `monitor.pt`; the four Mahalanobis monitors use
`monitor.npz`. Evaluation reports healthy alarms and post-onset detection delays for
noise and each frozen sensor, saving results in an `evaluation-*/` folder inside the
monitor run.

## Sensor identification

Run `uv run identify-sensors` to test which frozen sensor the
predictor identifies when it raises an alarm. The script selects the latest predictor
run for `MODEL`, or the explicit `MONITOR` run folder. Defaults are 20 complete episodes
per sensor, paired seeds starting at 50000, and fault onset at step 100.

The agent and monitor run normally until each episode terminates or truncates. At the
first post-onset alarm, the script makes one sensor prediction from the largest mean
normalized prediction error over the monitor's rolling score window. Only observations
available at that alarm are used. All eight features contribute to the alarm; the six
faultable continuous sensors are identification candidates. Fault labels and onset are
evaluator metadata and never enter the prediction model. Earlier false alarms are
recorded separately; episodes without a post-onset alarm are excluded from classification.

There is one evaluation: **identification accuracy among detected faults**. Per-sensor
accuracy is correct guesses divided by detected episodes for that true sensor. Sensors
with no detected episodes show N/A. Missed faults do not enter any accuracy denominator
or confusion-matrix cell. Use `src/noisy_rl/evaluate_monitor.py` to evaluate missed faults and healthy
false alarms separately.

Outputs are saved beside the checkpoint under `identification-*/`:

- `classification.png`: one annotated confusion matrix and a per-sensor accuracy plot.
- `metrics.json`: overall accuracy, confusion counts, per-sensor accuracy and support,
  plus the numbers of included and excluded episodes.
- `episodes.csv`: detected episodes only, with the true and predicted sensor, alarm step,
  episode length, and whether an alarm occurred before onset.
- `settings.json`: onset, seeds, monitor configuration, threshold, and evaluation rule.

## Weights & Biases

Training logs PPO metrics (episode returns, losses, and throughput) to W&B, records the
run settings, and uploads the final `agent.zip` and `settings.json` as a model artifact.
Local CSV and TensorBoard logs remain in the timestamped training folder.

Authenticate once, then train:

```bash
uv run wandb login
uv run train
```

Set `WANDB_PROJECT` and optionally `WANDB_ENTITY` in `src/noisy_rl/train.py` to choose the destination.
Each training invocation, including checkpoint continuation, creates a separate W&B run
named after its local folder; the checkpoint path is recorded in the configuration.

To train without a connection, use `WANDB_MODE=offline uv run train`, then upload
with `uv run wandb sync runs/<timestamp>/wandb/offline-run-*` when connected.
Use `WANDB_MODE=disabled uv run train` to disable W&B tracking and uploads.

## Files and configuration

Source code lives in `src/noisy_rl/`. The `monitors/` subpackage contains only the six
monitor implementations; the shared protocol, trajectory helpers, and workflows stay
at the package root. Tests and research notes stay in `tests/` and `docs/`, and generated
experiments stay under the repository-root `runs/` directory.

Configure workflows through module-level constants. The monitor training and evaluation
commands also accept the optional positional arguments described above.
`uv sync --locked` installs the package in editable mode, so source edits are picked up
by the commands immediately. `[project.scripts]` in `pyproject.toml` defines:

| Command | Workflow module |
| --- | --- |
| `uv run train` | `noisy_rl.train` |
| `uv run evaluate` | `noisy_rl.evaluate` |
| `uv run plot` | `noisy_rl.plot` |
| `uv run watch` | `noisy_rl.watch` |
| `uv run train-monitor` | `noisy_rl.train_monitor` |
| `uv run evaluate-monitor` | `noisy_rl.evaluate_monitor` |
| `uv run identify-sensors` | `noisy_rl.evaluate_sensor_identification` |

You can also run workflows as modules, for example `uv run python -m noisy_rl.train`.

| File | Responsibility |
| --- | --- |
| `src/noisy_rl/agent.py` | PPO construction, hyperparameters, loading, deterministic actions, model paths |
| `src/noisy_rl/train.py` | Training budget, GPU, seed, number of environments, optional checkpoint |
| `src/noisy_rl/faults.py` | LunarLander creation and episode-local noise/frozen-sensor wrapper |
| `src/noisy_rl/evaluate.py` | All six evaluation experiments; episode CSVs |
| `src/noisy_rl/plot.py` | Six separate experiment plots |
| `src/noisy_rl/watch.py` | Watch a saved agent in a window |
| `tests/test_faults.py` | Focused checks for timing, episode resets, seeding, and observations |

Functions and concrete types keep the flow explicit. Monitor behavior and persistence live
in each implementation, with a shared name-to-class lookup in `src/noisy_rl/monitor.py`. Algorithm-specific
creation/loading lives in `src/noisy_rl/agent.py`; when swapping algorithms, update that file and the PPO
settings recorded in `src/noisy_rl/train.py`. Errors propagate normally.

Training saves `runs/<timestamp>/agent.zip`, `settings.json`, `progress.csv`, and per-environment
episode logs. Evaluation saves a timestamped subfolder alongside its chosen agent, containing
`episodes.csv` and evaluation settings. Plotting adds seven PNGs: one per experiment and a pooled fault summary. `runs/` is gitignored.

By default training creates a fresh agent. To continue training, set `CHECKPOINT` in `src/noisy_rl/train.py`
to a `Path` pointing at an existing `agent.zip`. `TOTAL_STEPS` is then an additional budget,
and the result goes into a new timestamped folder. This restores PPO and optimizer state;
it starts fresh simulator episodes rather than reproducing the exact interrupted trajectory.

Evaluation and watching load the latest saved training folder by default. Set their `MODEL`
constant to select another agent. The functions also accept a filename as a Python parameter:

```python
from pathlib import Path
from noisy_rl.evaluate import evaluate
from noisy_rl.train import train

evaluate(Path("runs/<timestamp>/agent.zip"))
train(Path("runs/<timestamp>/agent.zip"))
```

Training automatically saves `training.png` in its run folder. It shows mean episode reward
and landing success rate over the last 50 completed episodes versus total environment steps,
including checkpoint steps when resuming. The separate green right axis shows landing rate
in percent and scales to observed rates so small changes remain visible. Training samples
stochastic actions; deterministic evaluation can achieve higher returns and landing rates.
Set `REWARD_WINDOW` in `src/noisy_rl/train.py` to change the window. Older training logs without
recorded outcomes can only show rewards; new training runs record both metrics.

During training, SB3's `EvalCallback` runs 20 deterministic healthy episodes every 50,000
training steps in a separate environment. Configure `EVAL_INTERVAL`, `EVAL_EPISODES`, and
`EVAL_SEED` in `src/noisy_rl/train.py`. Evaluation episodes never enter the training rollouts.
`training.png` adds a second panel with evaluation mean reward ± SD and landing success rate.
The run's `training-evaluation/` folder contains `evaluations.npz` and `best_model.zip`,
selected by highest mean evaluation reward. `agent.zip` remains the final training checkpoint.

To plot an older evaluation, set `RESULTS` in `src/noisy_rl/plot.py` or call `plot(path)` with its CSV path.
Evaluation uses 100 episodes per condition and runs independent conditions in parallel
using up to eight worker processes.
Each worker loads the saved model once and uses one PyTorch thread. Set `WORKERS` in
`src/noisy_rl/evaluate.py` to control parallelism, or use `WORKERS = 1` for serial evaluation.
Seeds and CSV row order are the same in both modes; settings record the worker count.

`src/noisy_rl/plot.py` writes a separate file for each experiment present in the CSV:

| Experiment | Plot file | Comparison |
| --- | --- | --- |
| Healthy | `healthy.png` | Reward histogram, mean ± SD, landing success, crash/outside and timeout rates |
| Noise growth rates | `noise_growth.png` | Return versus σ growth per step, sampled onset |
| Noise growth at step 100 | `noise_growth_fixed_onset.png` | Episode-return scatter, 30 reproducible log-uniform rates from 0.00001 to 0.1 |
| Fixed noise sigmas | `noise_fixed.png` | Boxplots of return for each fixed σ, sampled onset |
| Failure of each sensor | `failure_sensor.png` | Return boxplots per frozen sensor, sampled onset |
| Noise onset ranges | `noise_onset.png` | Episode-return scatter versus sampled onset, fixed growth rate |
| Failure onset ranges | `failure_onset.png` | Episode-return scatter versus sampled onset, random sensor |
| Fault onset heatmap | `fault_onset_heatmap.png` | Side-by-side mean return and landing success rate by onset range and condition; sample counts in footer |

`fault_summary.png` adds three boxplots for healthy, noise, and failure returns. It pools
all conditions within each fault type, giving every episode equal weight, and labels the
sample counts. Boxes show the middle 50%, the line marks the median, whiskers extend to
the farthest observations within 1.5 × IQR, and dots show outliers.

The sensor-failure figure has one boxplot per sensor, with medians, whiskers at 1.5 × IQR,
and individual episode dots.

Plots with episode return on the y axis use the same limits and ticks, covering every
plotted point, error bar, outlier, and reference line. The healthy histogram, outcome-rate
bars, and heatmap use their own scales.

Comparison plots show individual episodes and the healthy mean. Fixed-sigma boxplots show
the middle 50%, medians, and whiskers extending to observations within 1.5 × IQR; other
grouped comparisons show mean ± one standard deviation. Each onset figure shows only
individual returns against the sampled onset in episode steps. Markers distinguish episodes
that reached onset from those ending beforehand. All episodes remain included.
Episodes that finish before onset are valid outcomes of those ranges, so they remain in the
summary. Plotting expects the new CSV schema; rerun evaluation for older results.

## Fault experiments

Edit `EPISODES`, `GROWTH_RATES`, `NOISE_LEVELS`, `ONSET_RANGES`, and `GROWTH_RATE` in
`src/noisy_rl/evaluate.py` to adjust the sweeps. All six experiments always run, using one saved agent.
Set `PINK_NOISE = True` in `src/noisy_rl/evaluate.py` to use correlated pink sensor noise in all noise
experiments; the default `False` keeps the existing independent white noise. The episode CSV
records the selected mode in its `pink_noise` column and `settings.json` records it globally.
Each condition uses the same environment/fault episode seed list and deterministic actions.
The default is 20 episodes per condition. Growth-rate, fixed-sigma, and sensor sweeps use
the wrapper’s default onset range of 0–1000 episode steps, sampled uniformly and inclusively.
The onset sweeps sample from each configured inclusive range in episode action steps.
Plot descriptions read the recorded onset ranges from the CSV, including for older runs.
The failure onset sweep samples a sensor each episode, using the same seeds across ranges.

Faults progress **within an episode** and always reset with the environment. Each reset
clears the step counter and frozen value and samples a new onset and unforced sensor.
An explicit reset seed reproduces the fault draws as well as the environment episode.
Noise affects only the first six observations, using the same standard deviation in their
existing units, without clipping. Growing noise has σ zero at onset and then
`growth_rate * (episode_steps - onset)`. Fixed noise has its specified σ from onset.
Set `pink_noise=True` on `SensorFault` for correlated 1/f-like Gaussian sensor noise; the
default `pink_noise=False` keeps independent white Gaussian noise.
A failed sensor freezes at its observed value at onset until the end of that episode.
Neither fault changes rewards or the two leg-contact observations.

The environment records a landing when any step receives the +100 landing reward, including
when the episode times out. Landing takes precedence over crash/outside and timeout flags;
episodes without that reward are crash/outside if terminated, otherwise timeout. This shared
classification is used by training, agent evaluation, monitor evaluation, and plot metrics.
Evaluation reports returns, score ≥200 counts, landing success, crash/outside, and timeouts.
CSVs also record episode length, sampled onset, onset range, sensor, frozen value,
growth rate, fixed sigma, and final sigma. Older CSVs with `rest` outcomes remain readable;
rerun evaluation to apply the updated success definition to episodes formerly marked timeout.
There is no automatic reliability gate. These are evaluations of one trained agent,
not results across multiple training seeds. Tune growth rates after inspecting the sweeps.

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

Runtime packages and development tools are in `project.dependencies`; JupyterLab is
in the optional `notebook` dependency group.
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
