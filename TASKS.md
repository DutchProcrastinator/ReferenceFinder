# TASKS.md — ReferenceFinder

## Current Focus
- Added automatic lookalike exclusions (`exclude_lookalikes` + `--exclude` flag) and identify-then-judge spatial orientation grounding (`top_part_location`, `orientation`, `is_excluded_lookalike`) with Python-side consistency enforcement (`13/13` offline tests passing, pushed to `origin/main`).
- Ready to re-test on real queries (including `--clean-existing` on existing folders to filter out previously saved upside-down/lookalike images).

## Immediate Next Steps
1. Re-run with `--clean-existing` (e.g. `.venv/bin/python ref_finder.py "dildo" --clean-existing --exclude "vibrators, buttons, cords, rabbit arms"`) to test the stricter orientation and lookalike rejection against real results.
2. If upside-down images still occasionally slip through on an 8B VL model, evaluate a stronger local VL model on 24 GB VRAM (e.g., a 14B–32B quantized VL model) or add a dedicated lightweight second-pass orientation check.

## Active Bugs / Blockers
- None currently.

## Recently Completed
- `[2026-12-09]` Added lookalike exclusions (`exclude_lookalikes` + `--exclude`) and spatial orientation grounding (`top_part_location`, `orientation`, `is_excluded_lookalike`) in `describer.py`, `vl_judge.py`, and `cli.py` (`13/13` tests passing).
- `[2026-12-09]` Made default CLI output concise (saved images + summary counts only) and added `-v`/`--verbose` for `SKIP`/`REJECT`/`CLEAN` logs in `reference_finder/cli.py`.
- `[2026-12-09]` Added automatic local `ollama serve` startup (`ensure_ollama_running` in `reference_finder/llm_utils.py`, `--no-auto-start` flag in `cli.py`, wired in `vl_judge.py` and `describer.py`).
- `[2026-12-09]` Added auto-push-after-verified-changes rule to `AGENTS.md` and pushed latest commits to `origin/main`.
- `[2026-12-09]` Enforced strict default abliterated models on Ollama in `reference_finder/vl_judge.py` and `reference_finder/describer.py`, updated CLI help/docs, and added strict-default unit tests.
