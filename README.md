# ReferenceFinder

**ReferenceFinder** is a local Python CLI + localhost Web GUI tool that scrapes image search results (with SafeSearch off by default) and filters them through a **local Vision-Language Model** so only clear, high-quality reference images with no text, a single upright subject, and minimal background clutter are saved into `./images/<query>/`.

It keeps paginating through search results and query variations until the target number of approved images (default: `20`) is saved, or no more candidate images can be found.

## Quick Setup & Run Commands

### 1. Local AI Server (Ollama — Private, Uncensored, GPU-Accelerated)
Running a local OpenAI-compatible server via **Ollama** (or `llama-server` / LM Studio via `--api-base`) avoids loading PyTorch/Transformers inside Python and supports AMD ROCm GPUs automatically on Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

ReferenceFinder automatically launches `ollama serve` in the background (with a CLI notice) if local Ollama (`localhost:11434`) is not already running. *(Disable with `--no-auto-start`.)*

When `--model` is omitted on Ollama, ReferenceFinder always uses its abliterated VL default (auto-pulling it once if missing, rather than picking unrelated censored models that may already be installed):
- **Default VL judge & describer model:** `huihui_ai/qwen3-vl-abliterated:8b-instruct` (runs once at startup to generate the visual description, upright orientation rule, lookalike exclusions, and extra search queries, then evaluates candidate images without a second model download or VRAM swap)
- **Optional separate describer model (`--desc-model`):** e.g. `huihui_ai/qwen3-abliterated:1.7b` (runs once and immediately unloads from VRAM via `keep_alive: 0`)

*(Disable upfront description with `--no-describe`, or disable auto-pulling with `--no-pull`.)*

### 2. Python Environment Setup
```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Examples
```bash
# Default run: auto-pulls missing Ollama models, describes subject, and saves 20 clean upright images into ./images/coffee mug/
python3 ref_finder.py "coffee mug" -n 20 --no-bg

# Skip the small upfront describer model
python3 ref_finder.py "coffee mug" -n 20 --no-bg --no-describe

# Specify custom local models explicitly
python3 ref_finder.py "coffee mug" -n 20 --no-bg \
  --desc-model qwen3:1.7b \
  --model huihui_ai/qwen3-vl-abliterated:8b-instruct

# Re-verify existing images in ./images/coffee mug/ (deletes failing files) and top back up to 20
python3 ref_finder.py "coffee mug" -n 20 --no-bg --clean-existing

# Disambiguate an ambiguous query -> still saves into ./images/apple/ while searching & judging with the clarified meaning
python3 ref_finder.py "apple" -d "red gala apple fruit, whole" -n 20

# Multi-person/scene query (auto-detects person/scene mode, or force with --scene)
python3 ref_finder.py "street market" -n 20 --scene

# Dedicated NSFW real-photo sources (PornPics, RedGIFs, Erome, xHamster + DDG) or illustrated/hentai (e621)
python3 ref_finder.py "bukkake" -n 20 --scene --nsfw
python3 ref_finder.py "bukkake" -n 20 --scene --nsfw-art

# Ban bad saved images (deletes them and records SHA-256 + dHash in ./images/apple/_banned.json so they are never processed again)
python3 ref_finder.py -ban "apple" 12, 15, 17

# Launch the local Web GUI (127.0.0.1:8765, zero extra dependencies, live auto-refreshing VRAM & gallery ban/top-up controls)
python3 ref_finder.py --gui
# Or if installed via pip install -e .:
ref-finder-gui
```

### 4. Run Offline Tests
```bash
python3 -m unittest discover -s tests -v
```

### Key CLI Options
- `--gui` / `--port` / `--no-browser`: Launch the zero-dependency local Web GUI on `127.0.0.1` (default port `8765`; 2.5s auto-refreshing VRAM/Ollama status, SSE progress, **Results** / **Rejected** tabs with **Import** (`I`), **Clear Folder** / **Clear Rejected** with confirmation, gallery lightbox with `←`/`→` navigation, `F` to favorite, `D` to delete, `B` to ban, `Esc` to close, auto-advance on Ban/Delete, and Top Up).
- `-b, -ban, --ban`: Permanently ban saved image numbers in a folder (e.g. `-ban "apple" 12, 15, 17` or `"apple" -ban 12,15,17`), deleting the files and writing SHA-256 + perceptual `dHash` entries into `./images/<folder>/_banned.json` so exact and near-duplicate re-uploads are skipped before VLM inference.
- `-n, --count`: Target approved image count (default: `20`).
- `-o, --out-dir`: Parent directory for curated subject folders (default: `./images`, saving into `./images/<query>/`).
- `--no-bg`: Require plain/white/transparent/uniform backgrounds with zero clutter.
- `--allow-multiple`: Allow multiple subjects in one frame (still rejects multi-panel collages).
- `--allow-people`: Allow people, hands, or body parts in frame (automatically rejected by default for object-only queries).
- `--scene`: Force `person_or_scene` mode (allows people and multiple subjects, uses natural photo queries instead of white-background product queries; also auto-detected for human/action queries).
- `-g, --gender`: Target subject gender for `person_or_scene` queries: `female` *(default)*, `male`, `trans-woman` *(alias: `trans-female`)*, `trans-man` *(alias: `trans-male`)*, or `any` *(alias: `both`)*. Automatically ignored for object-only queries.
- `--orientation`: Override expected upright orientation rule (default: top/tip at top, base/bottom at bottom).
- `-d, --description`: Clarify what an ambiguous query means (e.g. `-d "red gala apple fruit, whole"`); feeds into the describer to steer **both** search queries (skipping the bare ambiguous term) and VLM judging while keeping the folder named after `query`.
- `--desc-model` / `--no-describe`: Use a separate describer model (auto-unloaded after describing) or disable the upfront description step (by default, the active VL model generates it).
- `--exclude`: Add extra lookalikes or unwanted variants to reject (supplements the describer's automatic lookalike exclusions, e.g. `--exclude "vibrators, buttons, cords"`).
- `--no-pull`: Disable automatic Ollama model pulling.
- `--no-auto-start`: Disable automatic startup of local `ollama serve` when not already running.
- `--keep-loaded`: Keep the local VL model loaded in Ollama VRAM after exit (by default, ReferenceFinder immediately unloads it with `keep_alive: 0` so VRAM is freed).
- `--clean-existing`: Re-check saved images in the output folder and delete failing ones before collecting more.
- `--min-score` / `--min-size`: Minimum VLM score `1–10` (default: `7`) and minimum short-side pixels (default: `400`).
- `--safesearch`: `off` (default), `moderate`, or `on`.
- `--nsfw` / `--nsfw-art`: Opt-in dedicated NSFW search sources (also toggleable as **NSFW Real** and **NSFW Art** in the Web GUI). `--nsfw` enables PornPics, RedGIFs, Erome, and xHamster ahead of DuckDuckGo; `--nsfw-art` enables e621, Danbooru, and Yande.re (illustrated/hentai/furry) with relaxed artwork judging; both can be combined.
- `--save-report`: Write `_report.json` with accepted, rejected, and skipped candidate URLs.
- `-j, --workers`: Max parallel VLM workers (default: auto-calculated from free GPU VRAM while reserving at least 4 GiB or 25% of total VRAM as system headroom; falls back to `1` on unknown/remote GPUs).
- `-v, --verbose`: Show detailed per-candidate `SKIP`, `REJECT`, and `CLEAN` logs (hidden by default so only saved images and summaries print).

## Architecture Map

```text
ReferenceFinder/
├── AGENTS.md                         # Auto-loaded agent rules, coding standards, and continuity protocol
├── README.md                         # Project overview, setup/CLI usage, and architecture map
├── TASKS.md                          # Live work tracker (focus, next steps, bugs, recently completed)
├── DECISIONS.md                      # Lightweight Architecture Decision Record (ADR) log
├── HANDOFF.md                        # Compact latest-session handoff summary (<40 lines)
├── pyproject.toml                    # Package metadata, Python >=3.10 requirement, and `ref-finder` / `ref-finder-gui` scripts
├── requirements.txt                  # Runtime dependencies (`ddgs`, `httpx`, `pillow`)
├── ref_finder.py                     # Executable CLI wrapper delegating to `reference_finder.cli:main`
├── reference_finder/
│   ├── __init__.py                   # Package marker and version/export namespace
│   ├── banlist.py                    # Persistent per-folder `_banned.json` store (SHA-256 + perceptual dHash) and index parser
│   ├── cli.py                        # Argument parsing, `-ban` command, `--clean-existing` audit, and main collection loop
│   ├── describer.py                  # Upfront `SubjectSpec` generator (reuses active VL model or unloads `--desc-model`)
│   ├── downloader.py                 # HTTP image fetching, Pillow validation, SHA-256 + dHash dedup, preview encoding
│   ├── favorites.py                  # Persistent per-folder `_favorites.json` store for starred 'great' references
│   ├── gui.py                        # Zero-dependency localhost Web GUI (`ThreadingHTTPServer` + SSE, auto-refreshing VRAM, gallery ban/top-up)
│   ├── llm_utils.py                  # Local model discovery, Ollama `/api/tags` & `/api/pull`, unload, VRAM detection, JSON/refusal parsing
│   ├── search.py                     # Breadth-first multi-source stream (DDG, Bing, Openverse, Wikimedia + opt-in NSFW sources) with adaptive switchover
│   └── vl_judge.py                   # OpenAI-compatible local VLM judge enforcing strict visual acceptance rules
└── tests/
    └── test_reference_finder.py      # Offline `unittest` suite using `httpx.MockTransport` and synthetic images
```
