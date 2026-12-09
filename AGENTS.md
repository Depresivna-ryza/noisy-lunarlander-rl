# Repository Guidelines

## Project Structure & Module Organization

This Python project trains and evaluates a PPO LunarLander agent under sensor faults. Source modules live in `src/noisy_rl/`:

- `agent.py`: algorithm construction, persistence, action selection, and model paths.
- `faults.py`: environment creation and episode-local sensor noise/failure behavior.
- `train.py`, `evaluate.py`, `plot.py`, `watch.py`: training, experiment sweeps, charts, and interactive playback.
- `monitor.py`: shared monitor protocol and persistence; `monitors/` contains only the six concrete implementations.
- `train_monitor.py`, `evaluate_monitor.py`, `evaluate_sensor_identification.py`: monitor workflows; `trajectories.py` collects healthy trajectories.

Keep algorithm-specific changes in `agent.py`; update the settings recorded by `train.py` when changing algorithms or hyperparameters. Tests live in `tests/`, and research notes in `docs/research.md`. Generated checkpoints, CSVs, settings, and PNGs belong under the gitignored `runs/` directory.

## Build, Test, and Development Commands

Use Python 3.12 and run commands from the repository root. `uv sync --locked` installs the package in editable mode; `[project.scripts]` in `pyproject.toml` defines the workflow commands:

```bash
uv sync --locked                 # Install the locked environment
uv run ruff check .              # Lint and check import ordering
uv run ruff format --check .     # Verify formatting
uv run basedpyright              # Run strict type checking
uv run pytest                   # Run the test suite
```

Run `uv run train`, then `uv run evaluate` and `uv run plot` individually to produce experiments and charts. `uv run watch` opens agent playback. Evaluation and playback require a saved model and select the latest training folder by default. Use `uv run train-monitor` and `uv run evaluate-monitor` for monitors, and `uv run identify-sensors` for predictor sensor identification. Configure runs through module-level constants. `train-monitor [monitor-name]` and `evaluate-monitor [monitor-folder]` accept optional positional arguments; other workflows use constants. Check current constants for defaults, since README examples may lag behind code.

## Coding Style & Naming Conventions

Use four-space indentation, a 100-character line limit, and Ruff formatting. Apply fixes with `uv run ruff check --fix .` and `uv run ruff format .`. Use `snake_case` for functions/variables, `PascalCase` for classes, and `UPPER_CASE` for configuration constants. Preserve explicit type annotations and compatibility with strict BasedPyright checks. Prefer small functions and concrete types.

## Testing Guidelines

Use pytest with `tests/test_*.py` files and descriptive `test_*` functions. Cover fault timing, resets, reproducible seeds, evaluation output, and plot semantics when changing those behaviors. Use lightweight environments, mocks, and `tmp_path` for isolated tests instead of full training runs. No coverage percentage is configured. Run all four development checks before submitting changes.

## Commit & Pull Request Guidelines

Existing commits use concise Conventional Commit subjects, such as `feat: evaluation and plots`; follow that pattern. PRs should explain the behavior change and validation performed, link relevant issues, and include sample charts when changing visualization output. Keep generated runs out of commits. Use `WANDB_MODE=disabled` for local training when tracking uploads are unnecessary.
