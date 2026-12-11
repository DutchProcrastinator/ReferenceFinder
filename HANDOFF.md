# HANDOFF.md — ReferenceFinder

Updated: 2026-12-11 · Branch: `main`

## 1. Completed
- **NSFW Art (`--nsfw-art`) Booru Fixes & New Sources**: Normalized natural-language queries to canonical booru tags (`furry` → `anthro`, `woman` → `female`/`1girl`, filler stripping, progressive tag fallback) in `reference_finder/search.py`, and added **Danbooru** (`_search_danbooru`) and **Yande.re** (`_search_yandere`) alongside **e621**.
- **Monochrome Filtering & Lenient `art_mode` Text Judging**: Added `wants_monochrome()` and `is_grayscale_image()` in `reference_finder/downloader.py` (plus VLM `clear` rule in `reference_finder/vl_judge.py`) to reject B&W/grayscale/monochrome images unless explicitly requested, and relaxed `art_mode` `text_rule` to default `text=false` (ignoring signatures, handles, URLs, sound effects, short speech bubbles, and background/clothing text).
- **Web GUI Rejected Tab & Clear Folder**: Added `<folder>/_rejected/` saving in `cli.py`, **Results** / **Rejected** tabs with **✓ Import** (`I` hotkey) and confirmed **Clear Folder** / **Clear Rejected** buttons in `reference_finder/gui.py`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`38/38` offline tests OK). Working tree is clean.
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Live Test**: Run `--nsfw-art` (e.g. `"furry"` with `gender=female` or `any`) in the Web GUI (`--gui --no-browser`), inspect the **Results** and **Rejected** tabs, and test **✓ Import** (`I`) and **Clear Folder**.
- **Files Needed (if tweaking anything found)**:
  1. `reference_finder/search.py` — `_normalize_booru_tags`, `_search_e621`, `_search_danbooru`, `_search_yandere`.
  2. `reference_finder/vl_judge.py` — `art_mode` rules in `build_judge_prompt`.
  3. `reference_finder/gui.py` — **Rejected** tab, **Import**, and **Clear Folder** endpoints/UI.
