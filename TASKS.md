# TASKS.md — ReferenceFinder

## Current Focus
- Upgraded `--description` enforcement to use factual `desc_obs` + 1–10 `desc_score` (`>= max(8, min_score)` required) with intensity-preserving describer rules, replaced `ThreadPoolExecutor` with daemon-thread `_DaemonPool` (fixing `Ctrl+C` exit hangs), added 10s per-download wall-clock deadline + AVIF warning suppression, and hardened `_clean_existing_folder` against externally deleted files (`20/20` offline tests passing, pushed to `origin/main`).
- Ready for live re-test on `./images/facial/` with `-d "lots of cum on face, porn" --clean-existing`.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "facial" -d "lots of cum on face, porn" --clean-existing -n 20` to verify stricter `desc_score >= 8/10` filtering, clean `Ctrl+C` exit, and VRAM unload.
2. When ready to build a GUI later, extract `run_pipeline()` from `reference_finder/cli.py` into a shared `reference_finder/pipeline.py` before adding a localhost Web UI.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-10]` Added `desc_obs` + `desc_score >= 8` description intensity enforcement (`describer.py`, `vl_judge.py`), replaced `ThreadPoolExecutor` with `_DaemonPool` to prevent `Ctrl+C` hangs, hardened `_clean_existing_folder` for deleted files, added 10s download deadline, and silenced Pillow AVIF warnings (`20/20` tests passing).
- `[2026-12-09]` Added automatic Ollama VL model VRAM unload on exit (`LocalVLJudge.unload()` + `_cleanup_judge()` in `cli.py`, opt-out `--keep-loaded`), verified live (13.89 GiB -> 2.51 GiB VRAM).
- `[2026-12-09]` Preserved verbatim `user_description` on `SubjectSpec`, enforced `desc_match` (`desc-mismatch`) in `vl_judge.py`/`cli.py`, and tightened `clear` to reject cropped/incomplete faces and glasses/obstructions.
- `[2026-12-09]` Upgraded `-d`/`--description` in `describer.py` and `cli.py` (`_build_search_queries`) to disambiguate search terms, `subject_type`, exclusions, and VLM judging while preserving `./images/<query>/` folder naming.
- `[2026-12-09]` Added `effects` (`has_effects` / `motion-or-effects`) rejection for vibration waves, motion lines, icons, and non-still motion, and tightened default object `clean_bg` rules in `vl_judge.py` and `cli.py`.
