# HANDOFF.md — ReferenceFinder

Updated: 2026-12-11 · Branch: `main`

## 1. Completed
- **Starred "Great" References (`_favorites.json`)**: Added `reference_finder/favorites.py` to persist starred images per folder and feed their traits/reasons/queries into `describer.py`, `vl_judge.py`, and `cli.py` so future runs focus on that style.
- **Web GUI Lightbox Hotkeys & Legend**: Added `F` (favorite/star), `D` (delete without banning), and `B` (ban & remove) hotkeys, card/lightbox star buttons, `POST /api/folders/<folder>/favorite`, and a `.lb-hotkeys` legend bar in `reference_finder/gui.py`.
- **Files Changed**: `reference_finder/favorites.py`, `reference_finder/describer.py`, `reference_finder/vl_judge.py`, `reference_finder/cli.py`, `reference_finder/gui.py`, `tests/test_reference_finder.py`, `README.md`, `TASKS.md`, `DECISIONS.md`, `HANDOFF.md`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`31/31` offline tests OK).
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Optional Live Check**: Test starring a few images (`F`) in the Web GUI (`--gui --no-browser`) and running a follow-up Top Up or `--nsfw-art` (`e621`) query to observe the starred focus hints in action.
- **Files Needed (if tweaking anything found)**:
  1. `reference_finder/favorites.py` — `_favorites.json` persistence and `build_favorite_focus_hints`.
  2. `reference_finder/gui.py` — Lightbox hotkeys (`←`/`→`, `F`, `D`, `B`, `Esc`) and `/favorite` endpoint.
  3. `reference_finder/describer.py` — `favorite_hints` prompt injection.
