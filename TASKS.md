# TASKS.md — ReferenceFinder

## Current Focus
- Added automatic `allow_people` detection in `describer.py`, `people`/`has_people` rejection in `vl_judge.py`, and `--allow-people` CLI override (`15/15` offline tests passing + live `allow_people` classification verified for object vs person queries), and pushed to `origin/main`.
- Ready for `--clean-existing` pass on `./dildo/` to remove images containing people/hands and top back up to 20.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "dildo" --clean-existing` to remove the 2 images with a person holding the object and replace them with clean object-only references.
2. Decide whether to expose a `--fast` shortcut for `huihui_ai/qwen3-vl-abliterated:4b-instruct`.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Added automatic `allow_people` detection in `describer.py`, `people`/`has_people` rejection in `vl_judge.py`, and `--allow-people` override in `cli.py` (`15/15` tests passing + live verified).
- `[2026-12-09]` Added VRAM-aware parallel VLM workers (`detect_gpu_vram`, `recommend_vlm_workers`, `-j`/`--workers`), concurrent download prefetching + 5s/6s timeouts, graceful `Ctrl+C`, and compact VLM JSON (8B sped up from `3.21s` to `0.66s/img`).
- `[2026-12-09]` Fixed `ddgs 9.x` `**kwargs` forwarding in `reference_finder/search.py` (restoring `page`, `max_results=100`, `safesearch="off"`) and added `bing` as a second search backend after `duckduckgo`.
- `[2026-12-09]` Fixed Qwen3 thinking-token truncation in `reference_finder/describer.py`, switched default describer to reuse the active 8B VL model (`--desc-model` remains optional), and added explicit fallback warning in `cli.py`.
- `[2026-12-09]` Added lookalike exclusions (`exclude_lookalikes` + `--exclude`) and spatial orientation grounding (`top_part_location`, `orientation`, `is_excluded_lookalike`) in `describer.py`, `vl_judge.py`, and `cli.py`.
