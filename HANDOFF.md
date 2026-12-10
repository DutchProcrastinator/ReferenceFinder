# HANDOFF.md — ReferenceFinder

Updated: 2026-12-10 · Branch: `main` (`9fae522`)

## 1. Completed
- **Local Web GUI (`--gui` / `ref-finder-gui`)**: Zero-dependency `ThreadingHTTPServer` on `127.0.0.1:8765` with 2.5s auto-refreshing GPU VRAM & Ollama status, real-time SSE progress, folder sidebar, gallery, and lightbox prev/next arrows (`←`/`→`/`Esc`) that auto-advance to the next image on Ban/Delete.
- **Persistent Image Banlist (`-ban <folder> <numbers...>`)**: Records SHA-256 + 64-bit perceptual `dHash` in `./images/<folder>/_banned.json`, deletes the image, and skips exact and near-duplicate re-uploads before VLM evaluation.
- **Multi-Source Search + Gender Targeting**: 4-source breadth-first `CandidateStream` (`duckduckgo`, `bing`, `openverse`, `wikimedia`) with automatic cold-streak/stall switchover, plus `-g`/`--gender` (`female` default on scenes; ignored for objects).
- **Files Changed**: `reference_finder/gui.py`, `reference_finder/banlist.py`, `reference_finder/cli.py`, `tests/test_reference_finder.py`, `pyproject.toml`, `.gitignore`, `AGENTS.md`, `README.md`, `DECISIONS.md`, `TASKS.md`.

## 2. Current State
- **Build & Tests**: Passing — `.venv/bin/python -m py_compile` and `.venv/bin/python -m unittest discover -s tests -v` (`26/26` offline tests OK).
- **Open Limitations (non-blocking)**:
  - Local 8B/4B VL models (`qwen3-vl-abliterated`) can still occasionally miss 180° upside-down objects.
  - Among zero-key sources, only DuckDuckGo honors `safesearch="off"`; Bing/Openverse/Wikimedia auto-skip quickly when low-yield on adult queries.

## 3. Next Step
- **Live GUI & Banlist End-to-End Test**: Launch `.venv/bin/python ref_finder.py --gui`, review `./images/facial/` in the lightbox (test `←`/`→` arrows + **⊘ Ban** auto-advance), and click **+ Top Up Missing** to refill to 20 images while verifying banned images are skipped pre-VLM.
- **Files Needed (if tweaking anything found)**:
  1. `reference_finder/gui.py` — Local HTTP/SSE server, lightbox navigation, and live VRAM status UI.
  2. `reference_finder/banlist.py` — `_banned.json` storage, SHA-256/dHash filtering, and `-ban` index parsing.
  3. `reference_finder/cli.py` — Pipeline event hooks, `-ban` command, and pre-VLM ban skipping.
