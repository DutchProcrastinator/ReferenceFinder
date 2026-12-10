# TASKS.md — ReferenceFinder

## Current Focus
- Added opt-in selectable NSFW search sources (`--nsfw` for real photos: PornPics, RedGIFs, Erome, xHamster; `--nsfw-art` for illustrated/hentai/furry: e621) in `reference_finder/search.py`, `reference_finder/cli.py`, and **NSFW Real** / **NSFW Art** toggles in `reference_finder/gui.py` (`29/29` offline tests passing).
- Built the zero-dependency localhost Web GUI (`reference_finder/gui.py`, `--gui` / `ref-finder-gui`) with live auto-refreshing VRAM/Ollama status (2.5s poll), real-time SSE run streaming, folder/gallery management, lightbox inspection, and 1-click Ban/Delete/Top-Up controls.

## Immediate Next Steps
1. Launch the local Web GUI (`.venv/bin/python ref_finder.py --gui`), toggle **NSFW Real**, and run `"bukkake"` to verify live yield and gallery curation.
2. Test lightbox `←`/`→` navigation, **⊘ Ban** auto-advance, and **+ Top Up Missing** on `./images/facial/` or `./images/bukkake/` while confirming `_banned.json` skips re-downloads pre-VLM.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).
- **NSFW search source availability:** Among public zero-key APIs tested cleanly without CAPTCHAs, DuckDuckGo honors `safesearch="off"`; Bing, Openverse, and Wikimedia contribute strongly on SFW/object queries and are auto-skipped quickly when low-yield on adult queries.

## Recently Completed
- `[2026-12-10]` Added selectable NSFW search backends (`--nsfw`: PornPics, RedGIFs, Erome, xHamster; `--nsfw-art`: e621) with **NSFW Real** and **NSFW Art** GUI toggles (`29/29` offline tests passing).
- `[2026-12-10]` Added lightbox left/right navigation arrows, `ArrowLeft`/`ArrowRight`/`Escape` keyboard shortcuts, position counter, and auto-advance to the next image after Ban/Delete in `reference_finder/gui.py`.
- `[2026-12-10]` Built zero-dependency local Web GUI (`reference_finder/gui.py`, `--gui` / `ref-finder-gui`) and persistent SHA-256+dHash image banlist (`reference_finder/banlist.py`, `-ban <folder> <numbers...>`, `_banned.json`) with `26/26` offline tests passing.
- `[2026-12-10]` Added `-g`/`--gender` (`female` default, `male`, `trans-woman`/`trans-female`, `trans-man`/`trans-male`, `any`/`both`) for `person_or_scene` queries across `describer.py`, `vl_judge.py`, and `cli.py`.
- `[2026-12-10]` Added Openverse + Wikimedia Commons sources to `search.py`, built controllable breadth-first `CandidateStream`, and wired automatic cold-streak (20 misses / 30s stall) + low-yield backend switchover into `cli.py`.
