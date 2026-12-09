# TASKS.md — ReferenceFinder

## Current Focus
- Changed default output directory to `./images/<query>/` (`--out-dir images`), added `images/` to `.gitignore`, moved existing `./dildo/` to `./images/dildo/`, verified `17/17` offline tests passing, and pushed to `origin/main`.
- Ready for live curation runs across both object and person/scene queries.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "dildo" --clean-existing` to clean `./images/dildo/` and top up to 20 clean object-only images.
2. Run a live scene query (e.g. `.venv/bin/python ref_finder.py "facial cumshot" -n 20`) to verify end-to-end scene curation into `./images/facial_cumshot/`.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Defaulted output path to `./images/<query>/` (`reference_finder/cli.py`), added `images/` to `.gitignore`, moved existing `./dildo/` to `./images/dildo/`, and added unit test (`17/17` tests passing).
- `[2026-12-09]` Added `object` vs `person_or_scene` auto-classification in `describer.py`, scene-aware framing/orientation checks in `vl_judge.py`, and `--scene` + startup mode display in `cli.py`.
- `[2026-12-09]` Added automatic `allow_people` detection in `describer.py`, `people`/`has_people` rejection in `vl_judge.py`, and `--allow-people` override in `cli.py`.
- `[2026-12-09]` Added VRAM-aware parallel VLM workers (`detect_gpu_vram`, `recommend_vlm_workers`, `-j`/`--workers`), concurrent download prefetching + 5s/6s timeouts, graceful `Ctrl+C`, and compact VLM JSON.
- `[2026-12-09]` Fixed `ddgs 9.x` `**kwargs` forwarding in `reference_finder/search.py` (restoring `page`, `max_results=100`, `safesearch="off"`) and added `bing` as a second search backend after `duckduckgo`.
