# MUNI presentation

LaTeX Beamer deck for *Runtime Monitoring of Sensor Faults in a PPO
LunarLander Agent*, built with the official
[MUNI beamer theme (mubeamer)](https://external_relations.pages.fi.muni.cz/document_templates/mubeamer/).

- `slides.pdf` — compiled 16:9 deck (16 main slides + 10 discussion slides)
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

Slides 2 and 3 embed the animations with LaTeX `animate`, preserving the GIFs'
10 fps timing. They start automatically and loop, without visible playback controls.
The `*_frames.pdf` files contain the lossless frame sequences used at build time;
the compiled `slides.pdf` includes everything needed for playback.

Open the PDF in Firefox 130+ (the deck uses `method=widget`), Acrobat Reader
desktop, or another viewer supported by `animate`, with PDF JavaScript enabled.
Viewers without animation support show the first frame. The standalone
`animations.html` page and GIF/MP4 files remain available for browser playback.

## Build

### Offline HTML deck

Open `slides.html` directly in a browser. It contains all 26 slides and both
looping animations, without external assets or visible animation controls.
Use the arrow keys or Space to navigate, Home/End to jump, and F for fullscreen.

After rebuilding the PDF, regenerate HTML with:

```bash
uv run --script presentation/export_html.py
```

The exporter requires Poppler's `pdftocairo`; `uv` installs its Python dependency
in an isolated script environment. Slides use SVG renderings of the compiled PDF,
with GIFs placed at the embedded animations' positions. The HTML preserves the
slide appearance, but does not provide editable slide text or PDF hyperlinks.

### PDF deck

From this directory, with a TeX Live installation that includes `beamer`,
`paratype` (PT Sans), `animate` and the mubeamer dependencies:

```bash
pdflatex -interaction=nonstopmode -halt-on-error slides.tex
pdflatex -interaction=nonstopmode -halt-on-error slides.tex
```

The source uses the standard pdfLaTeX preamble from the mubeamer example, so it
also works in Overleaf with the MUNI template.

The animated slides require the `animate` package and its dependencies. With
TinyTeX:

```bash
tlmgr install animate oberdiek media9 zref ocgx2
```

These are already installed in this environment.

## Metric convention

A pre-onset alarm is treated as a false positive and disqualifies the episode
from post-onset detection. The summary plots, detection-delay plots and sensor
identification use the same rule, so an episode cannot be counted both as a
false alarm and as a valid detection.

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
| 9–10 | Mahalanobis distance monitor and enlarged results | 1:00 |
| 11–12 | Prediction-error monitor and enlarged results | 1:10 |
| 13–14 | Delta-Mahalanobis monitor and enlarged results | 0:50 |
| 15–16 | Identification of the faulty sensor and enlarged results | 1:00 |

Discussion material (not timed): less successful monitors, pink versus white
noise, aggregate returns, frozen-sensor effects, detection delays for each
monitor, onset timing, predictor by sensor, and a frozen-`vy` score example.
