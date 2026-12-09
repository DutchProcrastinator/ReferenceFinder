# TASKS.md — ReferenceFinder

## Current Focus
- Fixed critical `ddgs 9.x` `**kwargs` signature bug in `reference_finder/search.py` (which was silently dropping `page`, `max_results`, and `safesearch="off"` and capping queries to 10 results) and added multi-backend pagination across `duckduckgo` + `bing` (`14/14` offline tests passing + verified 250+ unique candidates live).
- Pushed to `origin/main`; ready for full 20-image curation runs.

## Immediate Next Steps
1. Re-run `.venv/bin/python ref_finder.py "dildo" -n 20` (or `"coffee mug"`) to confirm full 20-image curation with the fixed pagination, SafeSearch-off, and 8B describer/judge pipeline.
2. If additional search sources beyond DuckDuckGo + Bing are ever needed, consider optional Wikimedia Commons / Openverse / Unsplash API providers for SFW queries or user-supplied Google Programmable Search API credentials.

## Active Bugs / Blockers
- None currently.

## Recently Completed
- `[2026-12-09]` Fixed `ddgs 9.x` `**kwargs` forwarding in `reference_finder/search.py` (restoring `page`, `max_results=100`, `safesearch="off"`) and added `bing` as a second search backend after `duckduckgo` (`14/14` tests passing + live 250-candidate yield verified).
- `[2026-12-09]` Fixed Qwen3 thinking-token truncation in `reference_finder/describer.py`, switched default describer to reuse the active 8B VL model (`--desc-model` remains optional), and added explicit fallback warning in `cli.py`.
- `[2026-12-09]` Added lookalike exclusions (`exclude_lookalikes` + `--exclude`) and spatial orientation grounding (`top_part_location`, `orientation`, `is_excluded_lookalike`) in `describer.py`, `vl_judge.py`, and `cli.py`.
- `[2026-12-09]` Made default CLI output concise (saved images + summary counts only) and added `-v`/`--verbose` for `SKIP`/`REJECT`/`CLEAN` logs in `reference_finder/cli.py`.
- `[2026-12-09]` Added automatic local `ollama serve` startup (`ensure_ollama_running` in `reference_finder/llm_utils.py`, `--no-auto-start` flag in `cli.py`, wired in `vl_judge.py` and `describer.py`).
