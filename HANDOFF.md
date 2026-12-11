# HANDOFF.md — ReferenceFinder

Updated: 2026-12-11 · Branch: `main`

## 1. Completed
- **Default Monochrome & No-Comics Filtering**: Rejected B&W/grayscale/monochrome images by default (`reference_finder/downloader.py`, `describer.py`, `cli.py`, `vl_judge.py`) and excluded comics by default in booru search (`reference_finder/search.py`) and `art_mode` VLM judging (`vl_judge.py`).
- **Lenient `art_mode` Text Judging**: Defaulted `text=false` in `art_mode` (`vl_judge.py`) while still rejecting comics, speech bubbles, and huge/obstructive text.
- **Franchise Disambiguation & Literal Search First**: Updated `describer.py` and `vl_judge.py` so context/franchise descriptions (e.g. `-d "pokemon"` for `"rule34 misty"`) don't invent outfit colors or require franchise creatures in frame, and prepended the literal user terms to `search_queries`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`40/40` offline tests OK). Working tree is clean.
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Further Live Testing**: Run additional `--nsfw-art` and SFW queries in the Web GUI (`--gui --no-browser`) and tune if any edge cases appear.
- **Files Needed**:
  1. `reference_finder/describer.py` — `build_describer_prompt` and `generate_subject_spec`.
  2. `reference_finder/vl_judge.py` — `build_judge_prompt`.
  3. `reference_finder/search.py` — booru tag normalization and comic filtering.
