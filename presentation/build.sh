#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

TINYTEX="${TINYTEX:-$HOME/.TinyTeX/bin/x86_64-linux}"
if [ -x "$TINYTEX/pdflatex" ]; then
  export PATH="$TINYTEX:$PATH"
fi

if ! command -v pdflatex >/dev/null 2>&1; then
  echo "pdflatex not found. Install TeX Live or set TINYTEX to the TinyTeX bin directory." >&2
  exit 1
fi

# Run twice: Beamer needs a second pass for page totals and outlines.
if command -v latexmk >/dev/null 2>&1; then
  # -g forces a rebuild even after a previous failed LaTeX run.
  latexmk -g -pdf -interaction=nonstopmode -halt-on-error slides.tex
else
  pdflatex -interaction=nonstopmode -halt-on-error slides.tex
  pdflatex -interaction=nonstopmode -halt-on-error slides.tex
fi
