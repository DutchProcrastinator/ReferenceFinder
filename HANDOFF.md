# HANDOFF.md — ReferenceFinder

Updated: 2026-12-11 · Branch: `main`

## 1. Completed
- **Default Monochrome Rejection**: Added `wants_monochrome()` and `is_grayscale_image()` in `reference_finder/downloader.py` and threaded `allow_grayscale` through `describer.py`, `cli.py`, and `vl_judge.py` so B&W/grayscale/monochrome images are rejected unless explicitly requested.
- **Lenient `art_mode` Text Judging**: Updated `text_rule` in `reference_finder/vl_judge.py` to default `text=false` in artwork (ignoring signatures, handles, URLs, dates, logos, corner watermarks, sound effects, character names, and background/clothing text).
- **No-Comics Filtering**: Added `_wants_comic()` / `_is_comic_post()` and `-comic` booru filtering in `reference_finder/search.py` (e621, Danbooru, Yande.re) plus explicit comic/speech-bubble rejection in `reference_finder/vl_judge.py`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`39/39` offline tests OK). Working tree is clean.
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Further Live Testing**: Run additional `--nsfw-art` and SFW queries in the Web GUI (`--gui --no-browser`) and tune if any edge cases appear.
- **Files Needed**:
  1. `reference_finder/search.py` — booru tag normalization and comic filtering.
  2. `reference_finder/vl_judge.py` — `art_mode` and monochrome/comic rules in `build_judge_prompt`.
  3. `reference_finder/downloader.py` — `is_grayscale_image` and `wants_monochrome`.
