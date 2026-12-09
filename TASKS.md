# TASKS.md — ReferenceFinder

## Current Focus
- Added explicit `effects` (`has_effects`) rejection for graphic motion/vibration overlays and non-still/motion-blurred shots, and tightened default object `clean_bg` rules in `vl_judge.py` (`17/17` offline tests passing, pushed to `origin/main`).
- Ready to re-clean `./images/vibrator/` (after moving `./vibrator/` into `./images/vibrator/`) with `--clean-existing` to replace images with motion effects or busy backgrounds.

## Immediate Next Steps
1. Move `./vibrator/` into `./images/vibrator/` and run `.venv/bin/python ref_finder.py "vibrator" --clean-existing` to verify that motion-effect/vibrating shots and cluttered backgrounds are removed and replaced.
2. Run a live scene query (e.g. `.venv/bin/python ref_finder.py "facial cumshot" -n 20`) to verify end-to-end scene curation into `./images/facial_cumshot/`.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Added `effects` (`has_effects` / `motion-or-effects`) rejection for vibration waves, motion lines, icons, and non-still motion, and tightened default object `clean_bg` rules in `vl_judge.py` and `cli.py` (`17/17` tests passing).
- `[2026-12-09]` Defaulted output path to `./images/<query>/` (`reference_finder/cli.py`), added `images/` to `.gitignore`, moved existing `./dildo/` to `./images/dildo/`, and added unit test.
- `[2026-12-09]` Added `object` vs `person_or_scene` auto-classification in `describer.py`, scene-aware framing/orientation checks in `vl_judge.py`, and `--scene` + startup mode display in `cli.py`.
- `[2026-12-09]` Added automatic `allow_people` detection in `describer.py`, `people`/`has_people` rejection in `vl_judge.py`, and `--allow-people` override in `cli.py`.
- `[2026-12-09]` Added VRAM-aware parallel VLM workers (`detect_gpu_vram`, `recommend_vlm_workers`, `-j`/`--workers`), concurrent download prefetching + 5s/6s timeouts, graceful `Ctrl+C`, and compact VLM JSON.
