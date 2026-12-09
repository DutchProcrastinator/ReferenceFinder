# TASKS.md — ReferenceFinder

## Current Focus
- Enforced strict default abliterated Ollama models (`huihui_ai/qwen3-vl-abliterated:8b-instruct` and `huihui_ai/qwen3-abliterated:1.7b`) when `--model`/`--desc-model` are omitted (`11/11` offline tests passing).
- Ready to push the strict-default commit to `origin/main` or run a live Ollama smoke test.

## Immediate Next Steps
1. Push the new commit on `main` to `origin/main` (`git push`) when confirmed by the user.
2. Run a live smoke test with Ollama (`python3 ref_finder.py "<subject>" -n 5 --save-report`) to verify auto-pull, subject description unload, and VLM curation on host GPU.
3. Review `_report.json` output on a real query and tune default VLM prompt rules in `reference_finder/vl_judge.py` if false positives or false negatives appear.

## Active Bugs / Blockers
- None currently.

## Recently Completed
- `[2026-12-09]` Enforced strict default abliterated models on Ollama in `reference_finder/vl_judge.py` and `reference_finder/describer.py`, updated CLI help/docs, and added strict-default unit tests (`11/11` passing).
- `[2026-12-09]` Added `.gitignore`, initialized Git on `main`, and published initial commit to `DutchProcrastinator/ReferenceFinder` on GitHub.
- `[2026-12-09]` Fixed the 3 `/api/tags` mock handlers in `tests/test_reference_finder.py` and added `LLMUtilsTests.test_ensure_model_available_auto_pull_and_no_pull`.
- `[2026-12-09]` Initialized agent continuity documentation system (`AGENTS.md`, `README.md`, `TASKS.md`, `DECISIONS.md`).
- `[2026-12-09]` Implemented Ollama auto-discovery, `/api/tags` inspection, and `/api/pull` auto-pulling in `reference_finder/llm_utils.py`, `reference_finder/describer.py`, and `reference_finder/vl_judge.py`.
