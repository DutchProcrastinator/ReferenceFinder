# TASKS.md — ReferenceFinder

## Current Focus
- Fixed silent describer JSON truncation/fallback (caused by Qwen3 `1.7b` burning `max_tokens` in `<think>` reasoning) and switched default upfront description to reuse the active 8B VL model (`huihui_ai/qwen3-vl-abliterated:8b-instruct`) with `reasoning_effort: "none"` (`13/13` offline tests passing + verified live against Ollama).
- Pushed to `origin/main`; ready for live curation re-test.

## Immediate Next Steps
1. Run `.venv/bin/python ref_finder.py "dildo" --clean-existing` to verify the live 8B description, lookalike exclusions, and grounded upright orientation filtering on real results.
2. If any domain-specific false rejections occur from overly strict generated exclusions (e.g. flared bases), refine `build_describer_prompt()` in `reference_finder/describer.py`.

## Active Bugs / Blockers
- None currently.

## Recently Completed
- `[2026-12-09]` Fixed Qwen3 thinking-token truncation in `reference_finder/describer.py`, switched default describer to reuse the active 8B VL model (`--desc-model` remains optional), and added explicit fallback warning in `cli.py` (`13/13` tests passing + live Ollama verified).
- `[2026-12-09]` Added lookalike exclusions (`exclude_lookalikes` + `--exclude`) and spatial orientation grounding (`top_part_location`, `orientation`, `is_excluded_lookalike`) in `describer.py`, `vl_judge.py`, and `cli.py`.
- `[2026-12-09]` Made default CLI output concise (saved images + summary counts only) and added `-v`/`--verbose` for `SKIP`/`REJECT`/`CLEAN` logs in `reference_finder/cli.py`.
- `[2026-12-09]` Added automatic local `ollama serve` startup (`ensure_ollama_running` in `reference_finder/llm_utils.py`, `--no-auto-start` flag in `cli.py`, wired in `vl_judge.py` and `describer.py`).
- `[2026-12-09]` Added auto-push-after-verified-changes rule to `AGENTS.md` and pushed latest commits to `origin/main`.
