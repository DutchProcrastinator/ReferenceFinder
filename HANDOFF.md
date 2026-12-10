# HANDOFF.md — ReferenceFinder

Updated: 2026-12-10 · Branch: `main`

## 1. Completed
- **Selectable NSFW Search Backends**: Added opt-in `--nsfw` (`pornpics`, `redgifs`, `erome`, `xhamster` + `duckduckgo`) and `--nsfw-art` (`e621` + `duckduckgo`) in `reference_finder/search.py` and `reference_finder/cli.py`, keeping default SFW/general searches untouched.
- **Web GUI Toggles & Live E2E Verified**: Added **NSFW Real** / **NSFW Art** toggles in `reference_finder/gui.py`. Live E2E test confirmed working (`"bukkake"` with **NSFW Real**, lightbox `←`/`→` navigation, **⊘ Ban** auto-advance, and **+ Top Up Missing**).
- **Files Changed**: `reference_finder/search.py`, `reference_finder/cli.py`, `reference_finder/gui.py`, `tests/test_reference_finder.py`, `README.md`, `TASKS.md`, `DECISIONS.md`, `HANDOFF.md`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`29/29` offline tests OK).
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Optional `--nsfw-art` (`e621`) Live Check**: Test **NSFW Art** in the GUI or `--nsfw-art` in the CLI on an illustrated/anime/furry query if needed.
- **Files Needed (if tweaking anything found)**:
  1. `reference_finder/search.py` — NSFW backend parsers (`pornpics`, `redgifs`, `erome`, `xhamster`, `e621`) and `resolve_backends`.
  2. `reference_finder/gui.py` — **NSFW Real** / **NSFW Art** toggles, lightbox navigation, and live VRAM status UI.
  3. `reference_finder/cli.py` — `--nsfw` / `--nsfw-art` flags and pipeline event hooks.
