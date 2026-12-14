# /// script
# requires-python = ">=3.12"
# dependencies = ["pikepdf>=10,<11"]
# ///
"""Export the compiled Beamer PDF to an offline HTML deck with GIF overlays.

Run with: uv run --script presentation/export_html.py
Requires pdftocairo (Poppler). Rebuild slides.pdf first after changing the deck.
"""

import base64
import html
import subprocess
import tempfile
from pathlib import Path

import pikepdf

ROOT = Path(__file__).resolve().parent
ANIMATIONS = {
    "0.0": "healthy_vs_frozen_vy.gif",
    "1.0": "lunarlander_observation_action_reward.gif",
}


def data_url(path: Path, media_type: str) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def main() -> None:
    slides: list[str] = []
    with pikepdf.open(ROOT / "slides.pdf") as pdf, tempfile.TemporaryDirectory() as work:
        for number, page in enumerate(pdf.pages, start=1):
            svg = Path(work) / f"slide-{number}.svg"
            subprocess.run(
                [
                    "pdftocairo",
                    "-svg",
                    "-f",
                    str(number),
                    "-l",
                    str(number),
                    str(ROOT / "slides.pdf"),
                    str(svg),
                ],
                check=True,
            )
            background = data_url(svg, "image/svg+xml")
            content = f'<img class="background" src="{background}" alt="Slide {number}">'
            x0, y0, x1, y1 = map(float, page.MediaBox)
            width, height = x1 - x0, y1 - y0
            for annotation in page.get("/Annots", []):
                name = str(annotation.get("/T", ""))
                if name not in ANIMATIONS:
                    continue
                left, bottom, right, top = map(float, annotation.Rect)
                style = (
                    f"left:{100 * (left - x0) / width:.6f}%;"
                    f"top:{100 * (y1 - top) / height:.6f}%;"
                    f"width:{100 * (right - left) / width:.6f}%;"
                    f"height:{100 * (top - bottom) / height:.6f}%;"
                )
                gif = ROOT / "figures" / ANIMATIONS[name]
                animation = data_url(gif, "image/gif")
                content += (
                    f'<img class="animation" data-src="{animation}" style="{style}" '
                    f'alt="{html.escape(gif.stem.replace("_", " "))}">'
                )
            slides.append(f'<section class="slide" hidden>{content}</section>')

    document = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Runtime Monitoring of Sensor Faults</title>
<style>
* { box-sizing: border-box; }
html, body { margin: 0; width: 100%; height: 100%; overflow: hidden; background: #111; }
body { display: grid; place-items: center; }
main { position: relative; width: min(100vw, 177.777778vh); aspect-ratio: 16 / 9; }
.slide { position: absolute; inset: 0; background: white; }
.background { display: block; width: 100%; height: 100%; }
.animation { position: absolute; }
</style>
<main aria-label="Presentation. Arrow keys change slides. F toggles fullscreen.">
SLIDE_CONTENT
</main>
<script>
const slides = Array.from(document.querySelectorAll('.slide'));
let current = -1;
function show(index) {
  index = Math.max(0, Math.min(slides.length - 1, index));
  if (index === current) return;
  if (current >= 0) {
    slides[current].hidden = true;
    slides[current].querySelectorAll('.animation').forEach(img => img.removeAttribute('src'));
  }
  current = index;
  slides[current].querySelectorAll('.animation').forEach(img => { img.src = img.dataset.src; });
  slides[current].hidden = false;
  history.replaceState(null, '', '#' + (current + 1));
  document.title = `Slide ${current + 1}/${slides.length} — Faulty LunarLander`;
}
function fromHash() {
  const number = Number(location.hash.slice(1));
  show(Number.isInteger(number) && number > 0 ? number - 1 : 0);
}
document.addEventListener('keydown', event => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].includes(event.key)) show(current + 1);
  else if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(event.key)) show(current - 1);
  else if (event.key === 'Home') show(0);
  else if (event.key === 'End') show(slides.length - 1);
  else if (event.key.toLowerCase() === 'f') {
    const change = document.fullscreenElement
      ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    change.catch(() => {});
  } else return;
  event.preventDefault();
});
window.addEventListener('hashchange', fromHash);
fromHash();
</script>
</html>
""".replace("SLIDE_CONTENT", "\n".join(slides))
    target = ROOT / "slides.html"
    target.write_text(document)
    print(f"Exported {len(slides)} slides to {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
