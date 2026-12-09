# TASKS.md — ReferenceFinder

## Current Focus
- Added verbatim `user_description` enforcement (`desc_match` / `desc-mismatch` in `vl_judge.py` and `cli.py`) and stricter full-frame/no-obstruction `clear` checks (rejecting cropped/incomplete faces and glasses/sunglasses/hands/censor-bar obstructions), verified with `18/18` passing offline tests and pushed to `origin/main`.
- Ready for `--clean-existing` re-check on `./images/facial/`.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "facial" -d "lots of cum on face, porn" --clean-existing -n 20` to remove images missing visible cum, cropped faces, or glasses obstructions and top back up to 20.
2. When ready to explore a GUI later, extract `run_pipeline()` from `reference_finder/cli.py` into a shared `reference_finder/pipeline.py` before building a lightweight localhost Web UI.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Preserved verbatim `user_description` on `SubjectSpec`, enforced `desc_match` (`desc-mismatch`) in `vl_judge.py`/`cli.py`, and tightened `clear` to reject cropped/incomplete faces and glasses/obstructions (`18/18` tests passing).
- `[2026-12-09]` Upgraded `-d`/`--description` in `describer.py` and `cli.py` (`_build_search_queries`) to disambiguate search terms, `subject_type`, exclusions, and VLM judging while preserving `./images/<query>/` folder naming.
- `[2026-12-09]` Added `effects` (`has_effects` / `motion-or-effects`) rejection for vibration waves, motion lines, icons, and non-still motion, and tightened default object `clean_bg` rules in `vl_judge.py` and `cli.py`.
- `[2026-12-09]` Defaulted output path to `./images/<query>/` (`reference_finder/cli.py`), added `images/` to `.gitignore`, moved existing `./dildo/` to `./images/dildo/`, and added unit test.
- `[2026-12-09]` Added `object` vs `person_or_scene` auto-classification in `describer.py`, scene-aware framing/orientation checks in `vl_judge.py`, and `--scene` + startup mode display in `cli.py`.
