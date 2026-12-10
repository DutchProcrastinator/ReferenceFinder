# HANDOFF.md — ReferenceFinder

Updated: 2026-12-10 · Branch: `main`

## 1. Completed
- **Selectable NSFW Search Backends**: Added opt-in `--nsfw` (real photos: `pornpics`, `redgifs`, `erome`, `xhamster` + `duckduckgo` fallback) and `--nsfw-art` (illustrated/hentai/furry: `e621` + `duckduckgo` fallback) in `reference_finder/search.py` and `reference_finder/cli.py`, keeping default SFW/general searches (`duckduckgo`, `bing`, `openverse`, `wikimedia`) untouched.
- **Web GUI Toggles**: Added **NSFW Real** (`#nsfw-real-check`) and **NSFW Art** (`#nsfw-art-check`) toggle pills plus live **Sources** label updates in `reference_finder/gui.py`.
- **Files Changed**: `reference_finder/search.py`, `reference_finder/cli.py`, `reference_finder/gui.py`, `tests/test_reference_finder.py`, `README.md`, `TASKS.md`, `DECISIONS.md`, `HANDOFF.md`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`29/29` offline tests OK, including `NSFWSearchBackendTests`).
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Live GUI & NSFW Source End-to-End Test**: Launch `.venv/bin/python ref_finder.py --gui`, toggle **NSFW Real**, run `"bukkake"` to verify live yield, and test lightbox `←`/`→` navigation, **⊘ Ban** auto-advance, and **+ Top Up Missing**.
- **Files Needed (if tweaking anything found)**:
  1. `reference_finder/search.py` — NSFW backend parsers (`pornpics`, `redgifs`, `erome`, `xhamster`, `e621`) and `resolve_backends`.
  2. `reference_finder/gui.py` — **NSFW Real** / **NSFW Art** toggles, lightbox navigation, and live VRAM status UI.
  3. `reference_finder/cli.py` — `--nsfw` / `--nsfw-art` flags and pipeline event hooks.
