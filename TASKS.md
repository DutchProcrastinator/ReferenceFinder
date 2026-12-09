# TASKS.md — ReferenceFinder

## Current Focus
- Implemented `object` vs `person_or_scene` auto-classification in `describer.py`, scene-aware prompt/orientation checks in `vl_judge.py`, and `--scene` CLI flag + startup `Mode:` readout (`16/16` offline tests passing + live verified on `dildo`, `coffee mug`, `cumshot`, `facial cumshot`, `bukkake`), and pushed to `origin/main`.
- Ready for full live curation runs across both object and person/scene queries.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "dildo" --clean-existing` to verify automatic removal of images containing people/hands and top-up to 20.
2. Run a live scene query (e.g. `.venv/bin/python ref_finder.py "facial cumshot" -n 20` or `--scene`) to verify end-to-end scene curation quality.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Added `object` vs `person_or_scene` auto-classification in `describer.py`, scene-aware framing/orientation checks in `vl_judge.py`, and `--scene` + startup mode display in `cli.py` (`16/16` tests passing + live verified).
- `[2026-12-09]` Added automatic `allow_people` detection in `describer.py`, `people`/`has_people` rejection in `vl_judge.py`, and `--allow-people` override in `cli.py`.
- `[2026-12-09]` Added VRAM-aware parallel VLM workers (`detect_gpu_vram`, `recommend_vlm_workers`, `-j`/`--workers`), concurrent download prefetching + 5s/6s timeouts, graceful `Ctrl+C`, and compact VLM JSON (8B sped up from `3.21s` to `0.66s/img`).
- `[2026-12-09]` Fixed `ddgs 9.x` `**kwargs` forwarding in `reference_finder/search.py` (restoring `page`, `max_results=100`, `safesearch="off"`) and added `bing` as a second search backend after `duckduckgo`.
- `[2026-12-09]` Fixed Qwen3 thinking-token truncation in `reference_finder/describer.py`, switched default describer to reuse the active 8B VL model (`--desc-model` remains optional), and added explicit fallback warning in `cli.py`.
