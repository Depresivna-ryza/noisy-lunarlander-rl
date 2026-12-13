# MUNI presentation

LaTeX Beamer deck for *Runtime Monitoring of Sensor Faults in a PPO
LunarLander Agent*, built with the official
[MUNI beamer theme (mubeamer)](https://external_relations.pages.fi.muni.cz/document_templates/mubeamer/).

- `slides.pdf` — compiled 16:9 deck (12 main slides + 10 discussion slides)
- `slides.tex` — source
- `figures/` — plots from the project's evaluation scripts and two animations
- `beamerthemeMU.sty`, `mubeamer/` — theme files (LPPL, see `mubeamer/LICENSE.tex`)

## Animations

- `animations.html` — browser page that plays both animations side by side
  with MP4 fallbacks.
- `figures/healthy_vs_frozen_vy.gif` — side-by-side healthy agent and frozen
  `vy` sensor (same policy, seed 30008, fault at step 180).
- `figures/lunarlander_observation_action_reward.gif` — one healthy episode
  with live observation, action and reward annotations.
- Matching `.mp4` files are provided in `figures/` for viewers that do not
  animate GIFs.

The PDF uses still frames; play the animations from `animations.html` or the
GIF/MP4 files.

## Build

From this directory, with a TeX Live installation that includes `beamer`,
`paratype` (PT Sans) and the mubeamer dependencies:

```bash
pdflatex -interaction=nonstopmode -halt-on-error slides.tex
pdflatex -interaction=nonstopmode -halt-on-error slides.tex
```

The source uses the standard pdfLaTeX preamble from the mubeamer example, so it
also works in Overleaf with the MUNI template.

## Timing

Main deck target 11:15; discussion material is available for the remainder of
the 15-minute slot.

| # | Slide | Time |
|---|-------|------|
| 1 | Title | 0:20 |
| 2 | Problem and approach | 0:50 |
| 3 | LunarLander environment | 0:50 |
| 4 | Baseline agent performance | 1:00 |
| 5 | Fault injection model | 1:20 |
| 6 | Selection of the noise growth rate | 0:50 |
| 7 | Fault severity depends on sensor and onset | 0:55 |
| 8 | Monitor design and threshold activation | 1:10 |
| 9 | Mahalanobis distance monitor | 1:00 |
| 10 | Prediction-error monitor | 1:10 |
| 11 | Delta-Mahalanobis monitor | 0:50 |
| 12 | Identification of the faulty sensor | 1:00 |

Discussion material (not timed): less successful monitors, pink versus white
noise, aggregate returns, frozen-sensor effects, detection delays for each
monitor, onset timing, predictor by sensor, and a frozen-`vy` score example.
