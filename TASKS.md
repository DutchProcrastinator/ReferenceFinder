# TASKS.md — ReferenceFinder

## Current Focus
- Expanded `search.py` to 4 zero-key sources (`duckduckgo`, `bing`, `openverse`, `wikimedia`) via breadth-first `CandidateStream`, and wired automatic cold-streak/timeout switchover into `cli.py` (auto-skips queries after 20 consecutive misses or 30s stall, and auto-skips low-yield backends after 2 zero-hit queries — zero new CLI flags), verified with `22/22` offline tests and pushed to `origin/main`.
- Ready for fast multi-source runs across both SFW and NSFW queries.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "facial" -d "bukkake facial porn" -n 20` to top `./images/facial/` up from 15/20 to 20/20 and verify automatic source switchover on low-yield backends.
2. Test an SFW query (e.g. `.venv/bin/python ref_finder.py "coffee mug" -n 20`) to verify all 4 sources (`duckduckgo`, `bing`, `openverse`, `wikimedia`) contribute cleanly.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).
- **NSFW search source availability:** Among public zero-key APIs tested cleanly without CAPTCHAs, DuckDuckGo honors `safesearch="off"`; Bing, Openverse, and Wikimedia contribute strongly on SFW/object queries and are auto-skipped quickly when low-yield on adult queries.

## Recently Completed
- `[2026-12-10]` Added Openverse + Wikimedia Commons sources to `search.py`, built controllable breadth-first `CandidateStream`, and wired automatic cold-streak (20 misses / 30s stall) + low-yield backend switchover into `cli.py` (`22/22` tests passing).
- `[2026-12-10]` Fixed `ddgs 9.16.1` `DuckduckgoImages` HTTP/2 `malformed headers` bug, switched `reference_finder/search.py` to breadth-first pagination, and silenced Pillow palette transparency warnings.
- `[2026-12-10]` Added `desc_obs` + `desc_score >= 8` description intensity enforcement (`describer.py`, `vl_judge.py`), replaced `ThreadPoolExecutor` with `_DaemonPool` to prevent `Ctrl+C` hangs, hardened `_clean_existing_folder` for deleted files, and added 10s download deadline.
- `[2026-12-09]` Added automatic Ollama VL model VRAM unload on exit (`LocalVLJudge.unload()` + `_cleanup_judge()` in `cli.py`, opt-out `--keep-loaded`), verified live (13.89 GiB -> 2.51 GiB VRAM).
- `[2026-12-09]` Preserved verbatim `user_description` on `SubjectSpec`, enforced `desc_match` (`desc-mismatch`) in `vl_judge.py`/`cli.py`, and tightened `clear` to reject cropped/incomplete faces and glasses/obstructions.
