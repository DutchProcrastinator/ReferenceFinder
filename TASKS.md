# TASKS.md — ReferenceFinder

## Current Focus
- Added automatic Ollama VRAM unload (`LocalVLJudge.unload()` with `keep_alive: 0`) on all CLI exit paths (normal finish, error, and `Ctrl+C`, opt-out via `--keep-loaded`), verified live freeing 11.38 GiB VRAM immediately and with `19/19` passing offline tests, pushed to `origin/main`.
- Ready for normal curation runs without leaving VRAM occupied after exit.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "facial" -d "lots of cum on face, porn" --clean-existing -n 20` to clean existing images and confirm `Unloaded ... from Ollama VRAM.` on exit.
2. When ready to explore a GUI later, extract `run_pipeline()` from `reference_finder/cli.py` into a shared `reference_finder/pipeline.py` before building a lightweight localhost Web UI.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Added automatic Ollama VL model VRAM unload on exit (`LocalVLJudge.unload()` + `_cleanup_judge()` in `cli.py`, opt-out `--keep-loaded`), verified live (13.89 GiB -> 2.51 GiB VRAM) and in `19/19` offline tests.
- `[2026-12-09]` Preserved verbatim `user_description` on `SubjectSpec`, enforced `desc_match` (`desc-mismatch`) in `vl_judge.py`/`cli.py`, and tightened `clear` to reject cropped/incomplete faces and glasses/obstructions.
- `[2026-12-09]` Upgraded `-d`/`--description` in `describer.py` and `cli.py` (`_build_search_queries`) to disambiguate search terms, `subject_type`, exclusions, and VLM judging while preserving `./images/<query>/` folder naming.
- `[2026-12-09]` Added `effects` (`has_effects` / `motion-or-effects`) rejection for vibration waves, motion lines, icons, and non-still motion, and tightened default object `clean_bg` rules in `vl_judge.py` and `cli.py`.
- `[2026-12-09]` Defaulted output path to `./images/<query>/` (`reference_finder/cli.py`), added `images/` to `.gitignore`, moved existing `./dildo/` to `./images/dildo/`, and added unit test.
