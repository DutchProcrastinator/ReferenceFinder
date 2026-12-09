# TASKS.md — ReferenceFinder

## Current Focus
- Repository initialized with Git, `.gitignore`, passing offline test suite (`10/10`), and published to GitHub (`DutchProcrastinator/ReferenceFinder`).
- Ready for live end-to-end verification or new feature work.

## Immediate Next Steps
1. Run a live smoke test with Ollama (`python3 ref_finder.py "<subject>" -n 5 --save-report`) to verify auto-pull, subject description unload, and VLM curation on host GPU.
2. Review `_report.json` output on a real query and tune default VLM prompt rules in `reference_finder/vl_judge.py` if false positives or false negatives appear.

## Active Bugs / Blockers
- None currently.

## Recently Completed
- `[2026-12-09]` Added `.gitignore`, initialized Git on `main`, and prepared initial push to `DutchProcrastinator/ReferenceFinder` on GitHub.
- `[2026-12-09]` Fixed the 3 `/api/tags` mock handlers in `tests/test_reference_finder.py` and added `LLMUtilsTests.test_ensure_model_available_auto_pull_and_no_pull` (`10/10` offline tests passing).
- `[2026-12-09]` Initialized agent continuity documentation system (`AGENTS.md`, `README.md`, `TASKS.md`, `DECISIONS.md`).
- `[2026-12-09]` Implemented Ollama auto-discovery, `/api/tags` inspection, and `/api/pull` auto-pulling in `reference_finder/llm_utils.py`, `reference_finder/describer.py`, and `reference_finder/vl_judge.py`.
- `[2026-12-09]` Built core ReferenceFinder CLI pipeline (`ref_finder.py`, `reference_finder/cli.py`, `search.py`, `downloader.py`, `describer.py`, `vl_judge.py`) and offline test suite (`tests/test_reference_finder.py`).
