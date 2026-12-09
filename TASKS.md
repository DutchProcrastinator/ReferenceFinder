# TASKS.md — ReferenceFinder

## Current Focus
- Implemented VRAM-aware parallel VLM workers (`-j`/`--workers` with system headroom), concurrent download prefetching with 5s/6s timeouts, graceful `Ctrl+C` handling, and compact VLM JSON (`15/15` offline tests passing, live benchmark ~4.9× faster on 8B: `3.21s -> 0.66s/img`), and pushed to `origin/main`.
- Live 4B vs 8B comparison completed (`huihui_ai/qwen3-vl-abliterated:4b-instruct` matched 8B on 12/12 images at `0.49s/img`; both 4B and 8B missed a 180° upside-down trap).

## Immediate Next Steps
1. Test a full `-n 20` run on real queries (e.g. `.venv/bin/python ref_finder.py "dildo" -n 20`) to verify smooth concurrent throughput and zero download stalls.
2. Decide whether to keep `8b-instruct` as default or offer a `--fast` shortcut for `huihui_ai/qwen3-vl-abliterated:4b-instruct` (and whether to relax or keep strict upside-down rejection given 4B/8B VLM limitations on 180° flips).

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-09]` Added VRAM-aware parallel VLM workers (`detect_gpu_vram`, `recommend_vlm_workers`, `-j`/`--workers`), concurrent download prefetching + 5s/6s timeouts, graceful `Ctrl+C`, and compact VLM JSON (`15/15` tests passing; 8B sped up from `3.21s` to `0.66s/img`, benchmarked against 4B at `0.49s/img`).
- `[2026-12-09]` Fixed `ddgs 9.x` `**kwargs` forwarding in `reference_finder/search.py` (restoring `page`, `max_results=100`, `safesearch="off"`) and added `bing` as a second search backend after `duckduckgo`.
- `[2026-12-09]` Fixed Qwen3 thinking-token truncation in `reference_finder/describer.py`, switched default describer to reuse the active 8B VL model (`--desc-model` remains optional), and added explicit fallback warning in `cli.py`.
- `[2026-12-09]` Added lookalike exclusions (`exclude_lookalikes` + `--exclude`) and spatial orientation grounding (`top_part_location`, `orientation`, `is_excluded_lookalike`) in `describer.py`, `vl_judge.py`, and `cli.py`.
- `[2026-12-09]` Made default CLI output concise (saved images + summary counts only) and added `-v`/`--verbose` for `SKIP`/`REJECT`/`CLEAN` logs in `reference_finder/cli.py`.
