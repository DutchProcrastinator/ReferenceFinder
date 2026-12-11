# HANDOFF.md — ReferenceFinder

Updated: 2026-12-11 · Branch: `main`

## 1. Completed
- **Default Monochrome & No-Comics Filtering**: Rejected B&W/grayscale/monochrome images by default (`reference_finder/downloader.py`, `describer.py`, `cli.py`, `vl_judge.py`) and excluded comics by default in booru search (`reference_finder/search.py`) and `art_mode` VLM judging (`vl_judge.py`).
- **Lenient `art_mode` Text Judging**: Defaulted `text=false` in `art_mode` (`vl_judge.py`) while still rejecting comics, speech bubbles, and huge/obstructive text.
- **Franchise Disambiguation & Booru `<character>_(<series>)` Tagging**: Updated `describer.py`/`vl_judge.py` to avoid inventing outfit colors or requiring franchise creatures in frame, stripped `rule34`/`r34`/`hentai`/`porn`/`fanart` in `search.py`, added `_booru_tag_attempts` (`<name>_(<series>)`), and ordered `NSFW_ILLUSTRATED_BACKENDS` as `("danbooru", "e621", "yandere")`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`41/41` offline tests OK). Working tree is clean.
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Live Test**: Re-run `"misty"` with description `"pokemon"` and **NSFW Art** enabled in the Web GUI (`--gui --no-browser`).
- **Files Needed**:
  1. `reference_finder/search.py` — `_booru_tag_attempts` and `NSFW_ILLUSTRATED_BACKENDS`.
  2. `reference_finder/describer.py` — `build_describer_prompt` and `generate_subject_spec`.
  3. `reference_finder/vl_judge.py` — `build_judge_prompt`.
