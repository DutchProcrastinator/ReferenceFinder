# TASKS.md — ReferenceFinder

## Current Focus
- Cleaned up default CLI output to show only meaningful progress (startup/pull notices, saved images, warnings, and summary counts), moving `SKIP`/`REJECT`/`CLEAN` logs behind `-v`/`--verbose` (`13/13` offline tests passing, pushed to `origin/main`).
- Ready for live end-to-end verification on host GPU.

## Immediate Next Steps
1. Run a live smoke test (`.venv/bin/python ref_finder.py "coffee mug" -n 5 --save-report`) to verify auto-start, auto-pull, concise output, and VLM curation on host GPU.
2. Review `_report.json` output on a real query and tune default VLM prompt rules in `reference_finder/vl_judge.py` if false positives or false negatives appear.

## Active Bugs / Blockers
- None currently.

## Recently Completed
- `[2026-12-09]` Made default CLI output concise (saved images + summary counts only) and added `-v`/`--verbose` for `SKIP`/`REJECT`/`CLEAN` logs in `reference_finder/cli.py` (`13/13` tests passing).
- `[2026-12-09]` Added automatic local `ollama serve` startup (`ensure_ollama_running` in `reference_finder/llm_utils.py`, `--no-auto-start` flag in `cli.py`, wired in `vl_judge.py` and `describer.py`).
- `[2026-12-09]` Added auto-push-after-verified-changes rule to `AGENTS.md` and pushed latest commits to `origin/main`.
- `[2026-12-09]` Enforced strict default abliterated models on Ollama in `reference_finder/vl_judge.py` and `reference_finder/describer.py`, updated CLI help/docs, and added strict-default unit tests.
- `[2026-12-09]` Added `.gitignore`, initialized Git on `main`, and published initial commit to `DutchProcrastinator/ReferenceFinder` on GitHub.
