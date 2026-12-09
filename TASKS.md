# TASKS.md — ReferenceFinder

## Current Focus
- Implemented automatic local `ollama serve` startup (with CLI status notice and `--no-auto-start` opt-out), verified with `12/12` passing offline tests, and pushed to `origin/main`.
- Ready for live end-to-end verification on host GPU.

## Immediate Next Steps
1. Run a live smoke test (`.venv/bin/python ref_finder.py "coffee mug" -n 5 --save-report`) to verify auto-start, auto-pull, subject description unload, and VLM curation on host GPU.
2. Review `_report.json` output on a real query and tune default VLM prompt rules in `reference_finder/vl_judge.py` if false positives or false negatives appear.

## Active Bugs / Blockers
- None currently.

## Recently Completed
- `[2026-12-09]` Added automatic local `ollama serve` startup (`ensure_ollama_running` in `reference_finder/llm_utils.py`, `--no-auto-start` flag in `cli.py`, wired in `vl_judge.py` and `describer.py`) with offline unit tests (`12/12` passing).
- `[2026-12-09]` Added auto-push-after-verified-changes rule to `AGENTS.md` and pushed latest commits to `origin/main`.
- `[2026-12-09]` Enforced strict default abliterated models on Ollama in `reference_finder/vl_judge.py` and `reference_finder/describer.py`, updated CLI help/docs, and added strict-default unit tests.
- `[2026-12-09]` Added `.gitignore`, initialized Git on `main`, and published initial commit to `DutchProcrastinator/ReferenceFinder` on GitHub.
- `[2026-12-09]` Fixed the 3 `/api/tags` mock handlers in `tests/test_reference_finder.py` and added `LLMUtilsTests.test_ensure_model_available_auto_pull_and_no_pull`.
