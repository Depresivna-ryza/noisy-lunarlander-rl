# MUNI presentation

LaTeX Beamer deck for *Runtime Monitoring of Sensor Faults in a PPO
LunarLander Agent*, built with the official
[MUNI beamer theme (mubeamer)](https://external_relations.pages.fi.muni.cz/document_templates/mubeamer/).

- `slides.pdf` — compiled 16:9 deck (14 main slides + 3 backup slides)
- `slides.tex` — source
- `figures/` — unmodified plots from the project's evaluation scripts
- `figures/healthy_vs_frozen_vy.gif` — side-by-side intro animation (same PPO agent; `vy` frozen at step 180)
- `beamerthemeMU.sty`, `mubeamer/` — theme files (LPPL, see `mubeamer/LICENSE.tex`)

## Build

From this directory, with a TeX Live installation that includes `beamer`,
`paratype` (PT Sans) and the mubeamer dependencies:

```bash
pdflatex -interaction=nonstopmode -halt-on-error slides.tex
pdflatex -interaction=nonstopmode -halt-on-error slides.tex
```

The source uses the standard pdfLaTeX preamble from the mubeamer example, so it
also works in Overleaf with the MUNI template.

## Timing (15-minute cut)

Target 14:10, hard stop 15:00.

| # | Slide | Time |
|---|-------|------|
| 1 | Title | 0:20 |
| 2 | Study design and research questions | 0:35 |
| 3 | Baseline agent performance | 1:00 |
| 4 | Fault injection model | 1:20 |
| 5 | Selection of the noise growth rate | 0:55 |
| 6 | Fault severity depends on sensor and onset | 1:10 |
| 7 | Frozen vertical velocity causes the largest degradation | 1:10 |
| 8 | Monitor design and calibration | 1:05 |
| 9 | Mahalanobis distance monitor | 1:10 |
| 10 | Prediction-error monitor | 1:15 |
| 11 | Threshold activation on a noisy episode | 0:50 |
| 12 | Delta-Mahalanobis monitor | 0:55 |
| 13 | Identification of the faulty sensor | 1:00 |
| 14 | Summary of findings | 0:55 |
| 15 | Conclusion | 0:30 |

Backup slides (not timed): aggregate episode returns, monitor comparison,
monitor score examples.
