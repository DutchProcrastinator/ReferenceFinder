# TASKS.md — ReferenceFinder

## Current Focus
- Added `-g`/`--gender` flag (`female` default, `male`, `trans-woman`, `trans-man`, `any` plus aliases `both`, `trans-female`, `trans-male`) applied strictly to `person_or_scene` queries in `describer.py`, `vl_judge.py`, and `cli.py` (automatically ignored on object-only queries), verified with `23/23` offline tests and pushed to `origin/main`.
- Ready for live curation runs with gender targeting and multi-source adaptive switchover.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "facial" -d "bukkake facial porn" -n 20` (default `-g female`) to top `./images/facial/` up from 15/20 to 20/20 and verify female gender targeting + source switchover.
2. Test an alternate gender flag (e.g. `-g male`, `-g trans-woman`, or `-g any`) on a scene query to confirm describer + VLM gender steering.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).
- **NSFW search source availability:** Among public zero-key APIs tested cleanly without CAPTCHAs, DuckDuckGo honors `safesearch="off"`; Bing, Openverse, and Wikimedia contribute strongly on SFW/object queries and are auto-skipped quickly when low-yield on adult queries.

## Recently Completed
- `[2026-12-10]` Added `-g`/`--gender` (`female` default, `male`, `trans-woman`/`trans-female`, `trans-man`/`trans-male`, `any`/`both`) for `person_or_scene` queries across `describer.py`, `vl_judge.py`, and `cli.py` (`23/23` tests passing).
- `[2026-12-10]` Added Openverse + Wikimedia Commons sources to `search.py`, built controllable breadth-first `CandidateStream`, and wired automatic cold-streak (20 misses / 30s stall) + low-yield backend switchover into `cli.py`.
- `[2026-12-10]` Fixed `ddgs 9.16.1` `DuckduckgoImages` HTTP/2 `malformed headers` bug, switched `reference_finder/search.py` to breadth-first pagination, and silenced Pillow palette transparency warnings.
- `[2026-12-10]` Added `desc_obs` + `desc_score >= 8` description intensity enforcement (`describer.py`, `vl_judge.py`), replaced `ThreadPoolExecutor` with `_DaemonPool` to prevent `Ctrl+C` hangs, hardened `_clean_existing_folder` for deleted files, and added 10s download deadline.
- `[2026-12-09]` Added automatic Ollama VL model VRAM unload on exit (`LocalVLJudge.unload()` + `_cleanup_judge()` in `cli.py`, opt-out `--keep-loaded`), verified live (13.89 GiB -> 2.51 GiB VRAM).
