# TASKS.md — ReferenceFinder

## Current Focus
- Built the zero-dependency localhost Web GUI (`reference_finder/gui.py`, `--gui` / `ref-finder-gui`) with live auto-refreshing VRAM/Ollama status (2.5s poll), real-time SSE run streaming, folder/gallery management, lightbox inspection, and 1-click Ban/Delete/Top-Up controls.
- Added persistent per-folder image banning (`reference_finder/banlist.py`, `_banned.json` storing SHA-256 + perceptual `dHash`) via both GUI and CLI (`-ban "facial" 12, 15, 17`), skipping exact and near-duplicate banned images before VLM evaluation (`26/26` offline tests passing).

## Immediate Next Steps
1. Launch the local Web GUI (`.venv/bin/python ref_finder.py --gui`) and test browsing `./images/facial/`, banning unwanted images, and clicking **+ Top Up Missing** to refill to 20.
2. Verify CLI banning directly on an existing folder (e.g. `.venv/bin/python ref_finder.py -ban "facial" 12, 15, 17`) and confirm `_banned.json` skips re-downloads on the next run.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).
- **NSFW search source availability:** Among public zero-key APIs tested cleanly without CAPTCHAs, DuckDuckGo honors `safesearch="off"`; Bing, Openverse, and Wikimedia contribute strongly on SFW/object queries and are auto-skipped quickly when low-yield on adult queries.

## Recently Completed
- `[2026-12-10]` Built zero-dependency local Web GUI (`reference_finder/gui.py`, `--gui` / `ref-finder-gui`) and persistent SHA-256+dHash image banlist (`reference_finder/banlist.py`, `-ban <folder> <numbers...>`, `_banned.json`) with `26/26` offline tests passing.
- `[2026-12-10]` Added `-g`/`--gender` (`female` default, `male`, `trans-woman`/`trans-female`, `trans-man`/`trans-male`, `any`/`both`) for `person_or_scene` queries across `describer.py`, `vl_judge.py`, and `cli.py`.
- `[2026-12-10]` Added Openverse + Wikimedia Commons sources to `search.py`, built controllable breadth-first `CandidateStream`, and wired automatic cold-streak (20 misses / 30s stall) + low-yield backend switchover into `cli.py`.
- `[2026-12-10]` Fixed `ddgs 9.16.1` `DuckduckgoImages` HTTP/2 `malformed headers` bug, switched `reference_finder/search.py` to breadth-first pagination, and silenced Pillow palette transparency warnings.
- `[2026-12-10]` Added `desc_obs` + `desc_score >= 8` description intensity enforcement (`describer.py`, `vl_judge.py`), replaced `ThreadPoolExecutor` with `_DaemonPool` to prevent `Ctrl+C` hangs, hardened `_clean_existing_folder` for deleted files, and added 10s download deadline.
