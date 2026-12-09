# TASKS.md — ReferenceFinder

## Current Focus
- Upgraded `-d`/`--description` to feed user clarification into `describer.py` and steer search queries in `cli.py:_build_search_queries` (skipping bare ambiguous terms like `"facial"` while keeping folder naming `./images/facial/`), verified with `18/18` passing offline tests + live Ollama output, and pushed to `origin/main`.
- Ready for live disambiguated searches (e.g. `facial` with `-d "lots of cum on face, porn"`).

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "facial" -d "lots of cum on face, porn" -n 20` (add `--clean-existing` if `./images/facial/` already has non-matching images) to test live disambiguated curation.
2. Run `.venv/bin/python ref_finder.py "vibrator" --clean-existing` (after moving `./vibrator/` to `./images/vibrator/` if needed) to verify `motion-or-effects` and tighter background filtering.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Upgraded `-d`/`--description` in `describer.py` and `cli.py` (`_build_search_queries`) to disambiguate search terms, `subject_type`, exclusions, and VLM judging while preserving `./images/<query>/` folder naming (`18/18` tests passing + live verified).
- `[2026-12-09]` Added `effects` (`has_effects` / `motion-or-effects`) rejection for vibration waves, motion lines, icons, and non-still motion, and tightened default object `clean_bg` rules in `vl_judge.py` and `cli.py`.
- `[2026-12-09]` Defaulted output path to `./images/<query>/` (`reference_finder/cli.py`), added `images/` to `.gitignore`, moved existing `./dildo/` to `./images/dildo/`, and added unit test.
- `[2026-12-09]` Added `object` vs `person_or_scene` auto-classification in `describer.py`, scene-aware framing/orientation checks in `vl_judge.py`, and `--scene` + startup mode display in `cli.py`.
- `[2026-12-09]` Added automatic `allow_people` detection in `describer.py`, `people`/`has_people` rejection in `vl_judge.py`, and `--allow-people` override in `cli.py`.
