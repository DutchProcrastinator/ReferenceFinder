# TASKS.md — ReferenceFinder

## Current Focus
- Fixed critical `ddgs 9.16.1` DuckDuckGo HTTP/2 `Connection: keep-alive` bug (`_patch_ddgs_duckduckgo_headers` in `search.py`), switched pagination to **breadth-first** (Page 1 of every query variation before digging into lower-relevance Pages 2..12), and silenced Pillow palette transparency warnings (`21/21` offline tests passing, pushed to `origin/main`).
- `./images/facial/` currently has 15/20 saved images from the diagnostic run; ready to top up the final 5 images quickly once DuckDuckGo's short rate-limit window clears.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "facial" -d "bukkake facial porn" -n 20` to top `./images/facial/` up from 15/20 to 20/20 using breadth-first Page-1 queries across variations.
2. Consider adding an optional `--max-pages` flag (or gentle backoff on DuckDuckGo rate-limits) if heavy back-to-back runs hit DuckDuckGo 202 throttling.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).

## Recently Completed
- `[2026-12-10]` Fixed `ddgs 9.16.1` `DuckduckgoImages` HTTP/2 `malformed headers` bug, switched `reference_finder/search.py` to breadth-first pagination (page 1 across all queries first), and silenced Pillow palette transparency warnings (`21/21` tests passing).
- `[2026-12-10]` Added `desc_obs` + `desc_score >= 8` description intensity enforcement (`describer.py`, `vl_judge.py`), replaced `ThreadPoolExecutor` with `_DaemonPool` to prevent `Ctrl+C` hangs, hardened `_clean_existing_folder` for deleted files, added 10s download deadline, and silenced Pillow AVIF warnings.
- `[2026-12-09]` Added automatic Ollama VL model VRAM unload on exit (`LocalVLJudge.unload()` + `_cleanup_judge()` in `cli.py`, opt-out `--keep-loaded`), verified live (13.89 GiB -> 2.51 GiB VRAM).
- `[2026-12-09]` Preserved verbatim `user_description` on `SubjectSpec`, enforced `desc_match` (`desc-mismatch`) in `vl_judge.py`/`cli.py`, and tightened `clear` to reject cropped/incomplete faces and glasses/obstructions.
- `[2026-12-09]` Upgraded `-d`/`--description` in `describer.py` and `cli.py` (`_build_search_queries`) to disambiguate search terms, `subject_type`, exclusions, and VLM judging while preserving `./images/<query>/` folder naming.
