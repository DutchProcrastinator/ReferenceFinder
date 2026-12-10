# AGENTS.md — ReferenceFinder

## Cold-Start Rules (Mandatory)
On every new chat or Turn 1, **BEFORE** exploring the codebase or editing any files, read:
1. `README.md` — project purpose, setup/run commands, and architecture map.
2. `TASKS.md` (and `HANDOFF.md` if present) — current focus, immediate next steps, active bugs/blockers, and recent history.
3. `DECISIONS.md` — recorded architectural decisions so intentional choices are not undone.

## State Sync Rules (Mandatory)
Before concluding any task or when asked for a handoff:
1. Verify all modified Python code compiles and passes the offline test suite (`python3 -m unittest discover -s tests -v`).
2. Update `TASKS.md`: refresh **Current Focus**, list the next **1–3 exact steps with file paths**, update **Active Bugs / Blockers**, and prune **Recently Completed** to the **last 5 items**.
3. Update `README.md` whenever setup, CLI flags, dependencies, or the directory/architecture map changes.
4. Log any non-obvious technical or architectural choices in `DECISIONS.md` using `[YYYY-MM-DD] Decision — Reason`.
5. Keep git commits atomic (one logical change per commit; do not mix unrelated refactors with feature/bug fixes), and after verifying tests pass on any meaningful change, push to `origin/main` without asking.

## Project Purpose & Tech Stack
**ReferenceFinder** is a local Python CLI + localhost Web GUI tool that scrapes image search results (with SafeSearch off by default) and curates clean visual reference datasets into `./images/<query>/` (default target: `20`, configurable via `-n`) using **local-only** LLM/VLM inference. It never calls public/cloud AI APIs because queries may involve explicit/adult reference material.

- **Runtime & Environment:** Fedora Linux 45, Python `>=3.10` (host: Python 3.15.2), AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM).
- **Dependencies:** `ddgs>=7.0.0`, `httpx>=0.27.0`, `pillow>=10.0.0` (standard library `argparse`, `http.server`, `unittest`, `json`, `hashlib`, `pathlib`).
- **Local AI Backend:** OpenAI-compatible local server (default: Ollama at `http://localhost:11434/v1`; supports `llama-server` / LM Studio via `--api-base`).
  - Default VL judge model: `huihui_ai/qwen3-vl-abliterated:8b-instruct` (strict default on Ollama when `--model` is omitted; auto-pulled via `/api/pull` unless `--no-pull`).
  - Default upfront describer: Reuses the active VL model (`huihui_ai/qwen3-vl-abliterated:8b-instruct`) with `reasoning_effort: "none"` to generate `SubjectSpec` (description, upright orientation rule, lookalike exclusions, search queries) without an extra download/VRAM swap. Passing `--desc-model` uses a separate model and unloads it via Ollama `keep_alive: 0`; disable with `--no-describe`.

## Coding Standards & Conventions
- **Local-only guarantee:** Never introduce cloud AI SDKs or remote inference endpoints.
- **Python style:** Use `from __future__ import annotations`, standard PEP 484 type hints, dataclasses for structured records (`SubjectSpec`, `VLVerdict`, `DownloadedImage`), and explicit custom error classes (`LLMConnectionError`, `VLMConnectionError`, `SearchBackendError`).
- **Offline-first testing:** Keep `tests/` runnable completely offline using `unittest`, `httpx.MockTransport`, and synthetic `PIL.Image` fixtures—never require a live Ollama server or live `ddgs` network calls.
- **Strict image acceptance contract:** Candidate images must pass technical pre-checks (`downloader.py`: real non-animated image, `>= 400px` short side default, aspect ratio `<= 4:1`, SHA-256 + 64-bit `dHash` dedup) AND VLM checks (`vl_judge.py`: `matches_subject`, `not has_text`, `single_reference` unless `--allow-multiple`, `correct_orientation`, `is_clear`, `clean_background`, `score >= min_score`).
- **Exhaustive pagination:** Never stop early before hitting `-n` approved images unless search candidates are genuinely exhausted or `--max-candidates` is explicitly set.

## Folder Conventions
- `/` — Entry script (`ref_finder.py`), packaging (`pyproject.toml`, `requirements.txt`), and continuity docs (`AGENTS.md`, `README.md`, `TASKS.md`, `DECISIONS.md`, `HANDOFF.md`).
- `reference_finder/` — Core Python package modules (`cli.py`, `gui.py`, `banlist.py`, `search.py`, `downloader.py`, `describer.py`, `vl_judge.py`, `llm_utils.py`).
- `tests/` — Offline `unittest` test suite (`test_reference_finder.py`).
- `images/<query>/` — Runtime output folders for curated images (gitignored; never commit downloaded reference datasets, `_banned.json`, or `_report.json` logs).
