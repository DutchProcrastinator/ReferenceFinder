# TASKS.md — ReferenceFinder

## Current Focus
- Added opt-in selectable NSFW search sources (`--nsfw` for real photos: PornPics, RedGIFs, Erome, xHamster; `--nsfw-art` for illustrated/hentai/furry: e621) in `reference_finder/search.py`, `reference_finder/cli.py`, and **NSFW Real** / **NSFW Art** toggles in `reference_finder/gui.py` (`29/29` offline tests passing).
- Built the zero-dependency localhost Web GUI (`reference_finder/gui.py`, `--gui` / `ref-finder-gui`) with live auto-refreshing VRAM/Ollama status (2.5s poll), real-time SSE run streaming, folder/gallery management, lightbox inspection, and 1-click Ban/Delete/Top-Up controls.

## Immediate Next Steps
1. Optional: test `--nsfw-art` (`e621`) live via CLI or GUI **NSFW Art** toggle on an illustrated/anime/furry query.
2. Optional: tune per-backend page sizes or add additional NSFW/SFW sources if needed.

## Active Bugs / Blockers
- **Known VLM limitation:** Both `qwen3-vl-abliterated:8b-instruct` and `:4b-instruct` can still miss 180° upside-down photos (both accepted a 180°-rotated coffee mug in live testing).
- **NSFW search source availability:** Among public zero-key APIs tested cleanly without CAPTCHAs, DuckDuckGo honors `safesearch="off"`; Bing, Openverse, and Wikimedia contribute strongly on SFW/object queries and are auto-skipped quickly when low-yield on adult queries.

## Recently Completed
- `[2026-12-11]` Fixed `cdn.donmai.us` `HTTP 403` downloads via per-host booru `Referer`/`User-Agent` headers in `reference_finder/downloader.py` and grounded `art_mode` short-description specs in `reference_finder/describer.py` without 8B outfit hallucinations (`42/42` offline tests passing).
- `[2026-12-11]` Stripped booru meta/site filler words (`rule34`, `r34`, `hentai`, `porn`, `fanart`), added `<character>_(<series>)` tag-attempt expansion (`_booru_tag_attempts`), and ordered `NSFW_ILLUSTRATED_BACKENDS` as `("danbooru", "e621", "yandere")` (`reference_finder/search.py`, `41/41` offline tests passing).
- `[2026-12-11]` Prevented describer/VLM from inventing unrequested outfit colors or requiring franchise creatures in frame for disambiguators like `-d "pokemon"`, and prepended the literal combined user terms to `search_queries` (`reference_finder/describer.py`, `reference_finder/vl_judge.py`, `40/40` offline tests passing).
- `[2026-12-11]` Excluded comics (`-comic` / `comic` / `4koma` post filtering in `reference_finder/search.py` and `single_rule`/`text_rule` in `reference_finder/vl_judge.py`) unless `"comic"`/`"manga"` is requested (`39/39` offline tests passing).
- `[2026-12-11]` Reject black-and-white/grayscale/monochrome images by default (unless requested in query/description/criteria) and further relax `art_mode` text judging to ignore sound effects, short speech bubbles, character names, and background/clothing text (`reference_finder/downloader.py`, `reference_finder/describer.py`, `reference_finder/cli.py`, `reference_finder/vl_judge.py`, `38/38` offline tests passing).
- `[2026-12-11]` Relaxed `art_mode` VLM rules (allowing artist signatures/corner text, illustrated backgrounds, and artistic sparkles/shading) and added **Danbooru** and **Yande.re** as zero-key NSFW Art sources alongside **e621** (`reference_finder/vl_judge.py`, `reference_finder/search.py`, `35/35` offline tests passing).
- `[2026-12-11]` Added **Rejected** images tab + **Import** (`I` hotkey) and **Clear Folder** / **Clear Rejected** buttons (with confirmation) to the Web GUI (`reference_finder/cli.py`, `reference_finder/gui.py`, `34/34` offline tests passing).
- `[2026-12-11]` Fixed `--nsfw-art` (`e621`) returning 0 results for `"furry"` by normalizing natural-language terms (`furry` -> `anthro`, `woman` -> `female`, etc.) with progressive tag fallback in `reference_finder/search.py`, and adding `art_mode` support across `describer.py`, `vl_judge.py`, and `cli.py` (`33/33` offline tests passing).
- `[2026-12-11]` Added `B` keyboard shortcut in the Web GUI lightbox to ban & remove the currently viewed image (`reference_finder/gui.py`, `31/31` offline tests passing).
