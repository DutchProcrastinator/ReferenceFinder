# HANDOFF.md — ReferenceFinder

Updated: 2026-12-11 · Branch: `main`

## 1. Completed
- **Booru CDN `HTTP 403` Fix**: Added `_download_headers_for_url()` in `reference_finder/downloader.py` sending `Referer` and `ReferenceFinder/0.1` `User-Agent` for `donmai.us`, `e621.net`, and `yande.re`.
- **Grounded `art_mode` Short-Description Specs**: Added a deterministic fast-path in `generate_subject_spec()` (`reference_finder/describer.py`) for `art_mode` with 1–2 word context descriptions (e.g. `"pokemon"`) so the 8B describer does not hallucinate outfit colors or companion creatures.
- **Earlier This Session**: Default monochrome rejection (`downloader.py`), lenient `art_mode` text judging (`vl_judge.py`), no-comics filtering (`search.py` + `vl_judge.py`), and `<character>_(<series>)` tag attempts (`search.py`).

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`42/42` offline tests OK). Working tree is clean.
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.

## 3. Next Step
- **Live Test**: Re-run `"misty"` with description `"pokemon"` and **NSFW Art** enabled in the Web GUI (`--gui --no-browser`).
- **Files Needed**:
  1. `reference_finder/downloader.py` — `_download_headers_for_url`.
  2. `reference_finder/describer.py` — `generate_subject_spec`.
  3. `reference_finder/search.py` — `_booru_tag_attempts` and `NSFW_ILLUSTRATED_BACKENDS`.
