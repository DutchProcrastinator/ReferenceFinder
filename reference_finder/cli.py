"""CLI entry point for ReferenceFinder."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from io import BytesIO
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any, Callable, Sequence

import httpx
from PIL import Image

from .favorites import build_favorite_focus_hints, load_favorite_filenames
from .banlist import (
    ban_indices_in_folder,
    is_banned_image,
    load_banned_entries,
    load_banned_hashes,
    parse_ban_indices,
)
from .describer import (
    GENDER_SEARCH_TERMS,
    SubjectSpec,
    fallback_subject_spec,
    generate_subject_spec,
    normalize_gender,
)
from .downloader import (
    DEFAULT_DOWNLOAD_TIMEOUT,
    DEFAULT_HEADERS,
    DownloadedImage,
    download_candidate,
    encode_preview,
    hamming_distance,
    load_existing_hashes,
    next_image_index,
    wants_monochrome,
)
from .llm_utils import (
    DEFAULT_VL_MODEL,
    LLMConnectionError,
    detect_gpu_vram,
    is_local_url,
    recommend_vlm_workers,
)
from .search import (
    ImageCandidate,
    SearchBackendError,
    iter_search_images,
    resolve_backends,
)
from .vl_judge import LocalVLJudge, VLMConnectionError, VLVerdict


BATCH_MAX_CONSECUTIVE_MISSES = 20
BATCH_MAX_STALL_SECONDS = 30.0
BATCH_MIN_TRIED_FOR_STALL = 8
BACKEND_MAX_COLD_QUERIES = 2


class _DaemonPool:
    """Lightweight daemon-thread worker pool that never blocks interpreter exit on Ctrl+C."""

    def __init__(self, max_workers: int, *, name_prefix: str = "worker") -> None:
        self._queue: queue.SimpleQueue[tuple[Future[Any], Callable[..., Any], tuple[Any, ...], dict[str, Any]] | None] = (
            queue.SimpleQueue()
        )
        self._closed = False
        self._workers: list[threading.Thread] = []
        for idx in range(max(1, max_workers)):
            thread = threading.Thread(
                target=self._run,
                name=f"{name_prefix}-{idx}",
                daemon=True,
            )
            thread.start()
            self._workers.append(thread)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            fut, fn, args, kwargs = item
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(result)

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        fut: Future[Any] = Future()
        if self._closed:
            fut.cancel()
            return fut
        self._queue.put((fut, fn, args, kwargs))
        return fut

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[0].cancel()
        for _ in self._workers:
            self._queue.put(None)


def slugify_folder_name(query: str) -> str:
    """Convert a search query into a safe folder name."""
    cleaned = re.sub(r"[^\w\s-]", "", query.strip(), flags=re.UNICODE)
    cleaned = re.sub(r"[-\s]+", "_", cleaned).strip("_")
    return cleaned.lower() or "references"


def _parse_gender_arg(value: str) -> str:
    try:
        return normalize_gender(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ref-finder",
        description=(
            "Scrape image search results and filter clean reference images "
            "using a local Vision-Language Model."
        ),
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Subject to search for (e.g. 'dildo' or 'bukkake').",
    )
    parser.add_argument(
        "-b",
        "--ban",
        nargs="+",
        default=None,
        metavar="ITEM",
        help=(
            "Ban saved image numbers in a folder so they are deleted and never downloaded/processed again "
            "(e.g. -ban 'facial' 12, 15, 17 or 'facial' --ban 12,15,17)."
        ),
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the local browser Web GUI on 127.0.0.1 instead of running a single CLI search.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local port for --gui (default: 8765).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="With --gui, start the local server without opening a browser tab automatically.",
    )
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=20,
        help="Target number of approved reference images to save (default: 20).",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=Path("images"),
        help="Parent directory where the subject folder is created (default: ./images).",
    )
    parser.add_argument(
        "--folder",
        default=None,
        help="Override output subfolder name (default: sanitized query).",
    )
    parser.add_argument(
        "--search-query",
        default=None,
        help="Override the primary search engine query while judging/naming with the main query.",
    )
    parser.add_argument(
        "--no-bg",
        action="store_true",
        help="Require plain/white/transparent/uniform backgrounds with zero clutter.",
    )
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help="Allow multiple instances in one frame (still rejects multi-panel collages).",
    )
    parser.add_argument(
        "--allow-people",
        action="store_true",
        help="Allow people, hands, or body parts in frame (by default rejected for object-only queries).",
    )
    parser.add_argument(
        "--scene",
        action="store_true",
        help=(
            "Force person/scene mode (allows people and multiple subjects, uses natural photo "
            "queries instead of white-background product queries)."
        ),
    )
    parser.add_argument(
        "-g",
        "--gender",
        type=_parse_gender_arg,
        default="female",
        help=(
            "Target subject gender for person/scene queries: female (default), male, "
            "trans-woman (alias: trans-female), trans-man (alias: trans-male), or any "
            "(alias: both). Automatically ignored for object-only queries."
        ),
    )
    parser.add_argument(
        "--orientation",
        default=None,
        help="Override expected orientation rule (default: upright with top/tip at top, base at bottom).",
    )
    parser.add_argument(
        "-d",
        "--description",
        default=None,
        help=(
            "Describe/clarify what the query means (e.g. 'lots of cum on face, porn') — "
            "used to steer both search queries and VLM filtering while keeping the folder named after query."
        ),
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help="Extra lookalikes or unwanted variants to reject (e.g. 'vibrators, buttons, cords').",
    )
    parser.add_argument(
        "--criteria",
        default=None,
        help="Extra visual requirement appended to the VLM evaluation prompt.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=7,
        help="Minimum VLM quality score (1-10) required to keep an image (default: 7).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=400,
        help="Minimum width/height in pixels for candidate images (default: 400).",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Optional cap on search candidates inspected (default: unlimited until target or exhausted).",
    )
    parser.add_argument(
        "--safesearch",
        choices=("off", "moderate", "on"),
        default="off",
        help="Search SafeSearch setting (default: off).",
    )
    parser.add_argument(
        "--nsfw",
        action="store_true",
        help=(
            "Enable dedicated NSFW real-photo sources (PornPics, RedGIFs, Erome, xHamster) "
            "ahead of DuckDuckGo."
        ),
    )
    parser.add_argument(
        "--nsfw-art",
        action="store_true",
        help=(
            "Enable dedicated NSFW illustrated/hentai/furry sources (e621) "
            "ahead of DuckDuckGo (can be combined with --nsfw)."
        ),
    )
    parser.add_argument(
        "--region",
        default="wt-wt",
        help="DuckDuckGo search region code (default: wt-wt).",
    )
    parser.add_argument(
        "--api-base",
        default=os.environ.get("REFFINDER_API_BASE", "http://localhost:11434/v1"),
        help="OpenAI-compatible local VLM endpoint (default: http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("REFFINDER_API_KEY", "local"),
        help="API key for the VLM endpoint if required (default: 'local').",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("REFFINDER_MODEL"),
        help=(
            f"Local VLM model ID (default on Ollama: {DEFAULT_VL_MODEL}, auto-pulled if missing)."
        ),
    )
    parser.add_argument(
        "--desc-model",
        default=os.environ.get("REFFINDER_DESC_MODEL"),
        help=(
            "Optional separate local model ID used once to describe the subject and then unloaded "
            "(default: reuse the active VL model)."
        ),
    )
    parser.add_argument(
        "--desc-api-base",
        default=None,
        help="Optional separate endpoint for --desc-model (defaults to --api-base).",
    )
    parser.add_argument(
        "--no-describe",
        action="store_true",
        help="Disable the small upfront describer model step and go straight to the VL check.",
    )
    parser.add_argument(
        "--no-pull",
        action="store_true",
        help="Do not automatically pull missing models from Ollama.",
    )
    parser.add_argument(
        "--no-auto-start",
        action="store_true",
        help="Do not automatically start 'ollama serve' if local Ollama is not running.",
    )
    parser.add_argument(
        "--keep-loaded",
        action="store_true",
        help="Keep the local VL model loaded in Ollama VRAM after exit (default: unload immediately).",
    )
    parser.add_argument(
        "--clean-existing",
        action="store_true",
        help="Re-check already saved images in the output folder and delete any that fail.",
    )
    parser.add_argument(
        "--no-vl",
        action="store_true",
        help="Skip VLM filtering and save valid deduplicated images directly.",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Write a _report.json log inside the output folder with accepted/rejected URLs.",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=None,
        help=(
            "Max parallel VLM workers (default: auto-calculated from free GPU VRAM while "
            "leaving headroom for the system)."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed per-candidate SKIP, REJECT, and CLEAN logs.",
    )
    return parser


def _format_reject_flags(verdict: VLVerdict) -> str:
    flags: list[str] = []
    if verdict.has_text:
        flags.append("text-detected")
    if verdict.has_effects:
        flags.append("motion-or-effects")
    if verdict.has_people:
        flags.append("people-present")
    if not verdict.single_reference:
        flags.append("multiple-items")
    if not verdict.correct_orientation:
        flags.append("bad-orientation")
    if verdict.is_excluded_lookalike:
        flags.append("lookalike")
    elif not verdict.matches_subject:
        flags.append("mismatch")
    if not verdict.matches_description:
        flags.append("desc-mismatch")
    if not verdict.is_clear:
        flags.append("unclear")
    if not verdict.clean_background:
        flags.append("cluttered-bg")
    if not flags:
        flags.append(f"low-score:{verdict.score}/10")
    return ", ".join(flags)


def _build_search_queries(
    query: str,
    *,
    search_query_override: str | None,
    user_description: str | None,
    subject_spec: SubjectSpec,
    strict_no_bg: bool,
) -> tuple[str, list[str]]:
    """Return ``(primary_search_term, extra_queries)`` for the search engine."""
    if search_query_override:
        return search_query_override, []

    if user_description and user_description.strip():
        clean_desc = re.sub(r"\s+", " ", re.sub(r"[,;]+", " ", user_description)).strip()
        gender_term = GENDER_SEARCH_TERMS.get(subject_spec.gender, "")
        combined = (
            f"{gender_term} {query.strip()} {clean_desc}".strip()
            if (subject_spec.subject_type == "person_or_scene" and gender_term and gender_term not in clean_desc.lower())
            else f"{query.strip()} {clean_desc}".strip()
        )
        ordered: list[str] = []
        for candidate in [*subject_spec.search_queries, combined]:
            cleaned = candidate.strip()
            if cleaned and cleaned.lower() != query.strip().lower() and cleaned not in ordered:
                ordered.append(cleaned)
        if not ordered:
            ordered.append(combined)
        primary, extras = ordered[0], ordered[1:]
    elif subject_spec.subject_type == "person_or_scene" and subject_spec.gender:
        gender_term = GENDER_SEARCH_TERMS.get(subject_spec.gender, "")
        fallback_primary = f"{gender_term} {query.strip()}".strip() if gender_term else query.strip()
        ordered = []
        for candidate in [*subject_spec.search_queries, fallback_primary]:
            cleaned = candidate.strip()
            if cleaned and cleaned.lower() != query.strip().lower() and cleaned not in ordered:
                ordered.append(cleaned)
        if not ordered:
            ordered.append(fallback_primary)
        primary, extras = ordered[0], ordered[1:]
    else:
        primary = query
        extras = list(subject_spec.search_queries)

    if strict_no_bg:
        for q in (f"{primary} white background", f"{primary} isolated"):
            if q not in extras:
                extras.append(q)
    return primary, extras


def _clean_existing_folder(
    target_dir: Path,
    judge: LocalVLJudge,
    args: argparse.Namespace,
    subject_spec: SubjectSpec,
) -> int:
    """Re-verify already saved images in ``target_dir`` and delete failing ones."""
    if not target_dir.is_dir():
        return 0
    removed = 0
    try:
        entries = sorted(target_dir.iterdir())
    except FileNotFoundError:
        return 0
    for path in entries:
        try:
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            data = path.read_bytes()
        except FileNotFoundError:
            # File was removed externally while cleanup was running — skip cleanly.
            continue
        except OSError:
            path.unlink(missing_ok=True)
            removed += 1
            if args.verbose:
                print(f"  CLEAN  Removed unreadable image: {path.name}")
            continue

        try:
            with Image.open(BytesIO(data)) as img:
                preview_b64, preview_mime = encode_preview(img)
        except Exception:
            path.unlink(missing_ok=True)
            removed += 1
            if args.verbose:
                print(f"  CLEAN  Removed unreadable image: {path.name}")
            continue

        verdict = judge.evaluate(
            preview_b64,
            preview_mime,
            subject=args.query,
            subject_spec=subject_spec,
            strict_no_bg=args.no_bg,
            require_single_item=False if (args.allow_multiple or args.scene) else None,
            allow_people=True if (args.allow_people or args.scene) else None,
            orientation_rule=args.orientation,
            min_score=args.min_score,
            custom_criteria=args.criteria,
        )
        if not verdict.accepted:
            path.unlink(missing_ok=True)
            removed += 1
            if args.verbose:
                print(f"  CLEAN  Removed {path.name} ({_format_reject_flags(verdict)}) - {verdict.reason}")
    return removed


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    """Normalize friendly single-dash multi-letter aliases like ``-ban`` -> ``--ban``."""
    raw = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    for tok in raw:
        if tok == "-ban":
            normalized.append("--ban")
        elif tok == "-gui":
            normalized.append("--gui")
        else:
            normalized.append(tok)
    return normalized


def run_ban_command(args: argparse.Namespace) -> int:
    """Handle ``-ban`` / ``--ban`` CLI invocations."""
    ban_tokens = list(args.ban or [])
    if args.query:
        subject = args.query
        index_tokens = ban_tokens
    else:
        if len(ban_tokens) < 2:
            print(
                "Error: --ban requires a folder/subject name and at least one image number "
                "(e.g. -ban 'facial' 12, 15, 17).",
                file=sys.stderr,
            )
            return 2
        subject = ban_tokens[0]
        index_tokens = ban_tokens[1:]

    try:
        indices = parse_ban_indices(index_tokens)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    folder_name = args.folder or slugify_folder_name(subject)
    target_dir = args.out_dir / folder_name
    if not target_dir.is_dir():
        print(f"Error: folder {target_dir}/ does not exist.", file=sys.stderr)
        return 1

    banned_files, missing = ban_indices_in_folder(target_dir, indices)
    for name in banned_files:
        print(f"Banned & removed {target_dir / name}")
    if missing:
        missing_str = ", ".join(str(m) for m in missing)
        print(f"Warning: image number(s) not found in {target_dir}/: {missing_str}", file=sys.stderr)
    total_banned = len(load_banned_entries(target_dir))
    print(f"Updated {target_dir / '_banned.json'} ({total_banned} banned image(s) total).")
    return 0 if banned_files else 1


def run_pipeline(
    args: argparse.Namespace,
    *,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    save_rejected: bool = False,
) -> int:
    def _emit(event_type: str, **payload: Any) -> None:
        if on_event is not None:
            try:
                on_event({"type": event_type, **payload})
            except Exception:
                pass

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    if not args.query or not str(args.query).strip():
        print("Error: query is required (or pass --gui or -ban).", file=sys.stderr)
        _emit("error", message="Query is required.")
        return 2
    if args.count <= 0:
        print("Error: --count must be at least 1.", file=sys.stderr)
        _emit("error", message="--count must be at least 1.")
        return 2
    if args.workers is not None and args.workers <= 0:
        print("Error: --workers must be at least 1.", file=sys.stderr)
        _emit("error", message="--workers must be at least 1.")
        return 2

    folder_name = args.folder or slugify_folder_name(args.query)
    target_dir = args.out_dir / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)
    _emit("start", folder=folder_name, target_dir=str(target_dir), target=args.count)

    judge: LocalVLJudge | None = None
    active_model: str | None = None
    judge_cleaned = False

    def _cleanup_judge() -> None:
        nonlocal judge_cleaned
        if judge is None or judge_cleaned:
            return
        judge_cleaned = True
        if not args.keep_loaded and active_model:
            if judge.unload():
                print(f"Unloaded {active_model} from Ollama VRAM.")
                _emit("log", message=f"Unloaded {active_model} from Ollama VRAM.")
        judge.close()

    auto_pull = not args.no_pull
    auto_start = not args.no_auto_start
    if not args.no_vl:
        judge = LocalVLJudge(
            api_base=args.api_base,
            api_key=args.api_key,
            model=args.model,
            auto_pull=auto_pull,
            auto_start=auto_start,
        )
        try:
            active_model = judge.resolve_model()
        except VLMConnectionError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            _emit("error", message=str(exc))
            _cleanup_judge()
            return 1
        print(f"Using local VLM: {active_model} ({args.api_base})")
        _emit("log", message=f"Using local VLM: {active_model}")
    else:
        print("VLM filtering disabled (--no-vl): saving valid non-duplicate images.")

    allow_multiple_flag = args.allow_multiple or args.scene
    allow_people_flag = args.allow_people or args.scene
    require_single_override = False if allow_multiple_flag else None
    allow_people_override = True if allow_people_flag else None
    starred_files = load_favorite_filenames(target_dir)
    favorite_hints = build_favorite_focus_hints(target_dir)
    if starred_files:
        msg = f"Using {len(starred_files)} starred great image(s) to focus search & judging."
        print(msg)
        _emit("log", message=msg)
    if args.no_vl or args.no_describe:
        subject_spec = fallback_subject_spec(
            args.query,
            orientation_override=args.orientation,
            description_override=args.description,
            exclude_override=args.exclude,
            gender=args.gender,
            require_single_item=not allow_multiple_flag,
            allow_people=allow_people_flag,
            art_mode=bool(getattr(args, "nsfw_art", False)),
        )
        subject_spec.favorite_hints = favorite_hints
    else:
        try:
            subject_spec = generate_subject_spec(
                args.query,
                api_base=args.desc_api_base or args.api_base,
                api_key=args.api_key,
                desc_model=args.desc_model,
                vl_model=active_model,
                auto_pull=auto_pull,
                auto_start=auto_start,
                orientation_override=args.orientation,
                description_override=args.description,
                exclude_override=args.exclude,
                gender=args.gender,
                require_single_override=require_single_override,
                allow_people_override=allow_people_override,
                favorite_hints=favorite_hints,
                art_mode=bool(getattr(args, "nsfw_art", False)),
            )
        except LLMConnectionError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            _cleanup_judge()
            return 1
        except KeyboardInterrupt:
            print("\nInterrupted.", file=sys.stderr)
            _cleanup_judge()
            return 130
        if subject_spec.used_fallback:
            print(
                f"Warning: {subject_spec.used_model or 'describer'} returned unparseable output; "
                "using fallback specification:"
            )
        elif subject_spec.used_model:
            unload_note = " (unloaded)" if subject_spec.unloaded else ""
            print(f"Subject description from {subject_spec.used_model}{unload_note}:")
        else:
            print("Subject specification:")
        allow_grayscale = wants_monochrome(
            args.query,
            getattr(args, "description", "") or "",
            getattr(args, "criteria", "") or "",
        )
        subject_spec.allow_grayscale = allow_grayscale
        if subject_spec.allow_people:
            gender_note = f", gender={subject_spec.gender or 'any'}"
            mode_label = f"person/scene (people allowed{gender_note})"
        else:
            mode_label = "object (no people/hands)"
        print(f"  Mode:        {mode_label}")
        print(f"  Description: {subject_spec.visual_description}")
        print(f"  Orientation: {subject_spec.orientation_rule}")
        if subject_spec.exclude_lookalikes:
            print(f"  Exclusions:  {subject_spec.exclude_lookalikes}")
        _emit(
            "spec",
            mode=mode_label,
            description=subject_spec.visual_description,
            orientation=subject_spec.orientation_rule,
            exclusions=subject_spec.exclude_lookalikes,
            subject_type=subject_spec.subject_type,
            gender=subject_spec.gender,
        )

    if _is_cancelled():
        _cleanup_judge()
        _emit("done", cancelled=True, saved=0, total=len(load_existing_hashes(target_dir)[0]), target=args.count)
        return 130

    if args.clean_existing and judge is not None:
        try:
            removed = _clean_existing_folder(target_dir, judge, args, subject_spec)
            if removed:
                print(f"Removed {removed} non-conforming existing image(s) from {target_dir}/.")
                _emit("log", message=f"Cleaned {removed} non-conforming existing image(s).")
        except VLMConnectionError as exc:
            print(f"Error communicating with VLM while cleaning existing files: {exc}", file=sys.stderr)
            _emit("error", message=str(exc))
            _cleanup_judge()
            return 1
        except KeyboardInterrupt:
            print("\nInterrupted while cleaning existing files.", file=sys.stderr)
            _cleanup_judge()
            return 130

    seen_sha256, seen_dhashes = load_existing_hashes(target_dir)
    banned_sha256, banned_dhashes = load_banned_hashes(target_dir)
    existing_count = len(seen_sha256)
    if banned_sha256:
        _emit("log", message=f"Loaded {len(banned_sha256)} banned image hash(es) for {folder_name}/.")
    if existing_count >= args.count:
        print(
            f"Folder {target_dir} already contains {existing_count} images "
            f"(target: {args.count}). Nothing to do."
        )
        _cleanup_judge()
        _emit(
            "done",
            cancelled=False,
            saved=0,
            total=existing_count,
            target=args.count,
            inspected=0,
            skipped=0,
            rejected=0,
        )
        return 0

    needed = args.count - existing_count
    next_idx = next_image_index(target_dir)
    search_term, extra_queries = _build_search_queries(
        args.query,
        search_query_override=args.search_query,
        user_description=args.description,
        subject_spec=subject_spec,
        strict_no_bg=args.no_bg,
    )
    if args.description and not args.search_query:
        preview_terms = [search_term, *extra_queries[:3]]
        print(f"  Search:      {', '.join(preview_terms)}")

    if judge is not None:
        if args.workers is not None:
            vlm_workers = args.workers
            print(f"Concurrency: {vlm_workers} VLM worker(s) (--workers)")
        else:
            vram = detect_gpu_vram()
            vlm_workers = recommend_vlm_workers(vram, is_local=is_local_url(args.api_base))
            if vram is not None and is_local_url(args.api_base):
                print(
                    f"Concurrency: {vlm_workers} VLM worker(s) "
                    f"(auto from {vram.free_mb / 1024:.1f}/{vram.total_mb / 1024:.1f} GiB free VRAM)"
                )
    else:
        vlm_workers = 1

    dl_workers = max(4, vlm_workers * 2)

    nsfw_real = bool(getattr(args, "nsfw", False))
    nsfw_illustrated = bool(getattr(args, "nsfw_art", False))
    active_backends = resolve_backends(
        nsfw_real=nsfw_real,
        nsfw_illustrated=nsfw_illustrated,
    )

    print(
        f"Searching for {args.query!r} (safesearch={args.safesearch}, "
        f"sources={','.join(active_backends)}) -> "
        f"saving {needed} more approved image(s) into {target_dir}/"
    )
    if nsfw_real or nsfw_illustrated:
        _emit("log", message=f"NSFW sources enabled: {', '.join(active_backends)}")

    saved = 0
    skipped = 0
    rejected = 0
    inspected = 0
    refusal_streak = 0
    interrupted = False
    report_entries: list[dict[str, object]] = []
    inflight_sha256: set[str] = set()
    inflight_dhashes: list[int] = []
    last_seen_backend = ""
    batch_key: tuple[str, str] | None = None
    batch_misses = 0
    batch_saved = 0
    batch_last_hit_at = time.monotonic()
    backend_cold_queries: dict[str, int] = {}

    def _is_duplicate(img: DownloadedImage) -> str | None:
        if is_banned_image(img.sha256, img.dhash, banned_sha256, banned_dhashes):
            return "banned image"
        if img.sha256 in seen_sha256 or img.sha256 in inflight_sha256:
            return "exact duplicate"
        if any(hamming_distance(img.dhash, prev) <= 4 for prev in seen_dhashes):
            return "near-duplicate"
        if any(hamming_distance(img.dhash, prev) <= 4 for prev in inflight_dhashes):
            return "near-duplicate"
        return None

    def _record_skip(pos: int, cand: ImageCandidate, reason: str) -> None:
        nonlocal skipped
        skipped += 1
        if args.verbose:
            print(f"  [{pos}] SKIP   ({reason}) {cand.url}")
        if args.save_report:
            report_entries.append({"url": cand.url, "status": "skipped", "reason": reason})
        _emit(
            "stats",
            inspected=inspected,
            skipped=skipped,
            rejected=rejected,
            saved=saved,
            total=existing_count + saved,
            target=args.count,
            log=f"[{pos}] SKIP ({reason})" if args.verbose else None,
        )

    def _save_approved(
        pos: int,
        cand: ImageCandidate,
        img: DownloadedImage,
        verdict_info: str,
        *,
        score: int | None = None,
        desc_score: int | None = None,
        reason: str = "",
    ) -> None:
        nonlocal next_idx, saved
        filename = f"{next_idx:03d}_{img.sha256[:8]}{img.extension}"
        out_path = target_dir / filename
        out_path.write_bytes(img.raw_bytes)

        seen_sha256.add(img.sha256)
        seen_dhashes.append(img.dhash)
        next_idx += 1
        saved += 1

        total_now = existing_count + saved
        prefix = f"[{pos}] " if args.verbose else ""
        print(
            f"  {prefix}Saved ({total_now}/{args.count}) "
            f"{filename} [{img.width}x{img.height}] ({verdict_info})"
        )
        if args.save_report:
            report_entries.append(
                {
                    "file": filename,
                    "url": cand.url,
                    "status": "kept",
                    "width": img.width,
                    "height": img.height,
                    "score": score,
                    "desc_score": desc_score,
                    "reason": reason,
                    "info": verdict_info,
                }
            )
        _emit(
            "saved",
            folder=folder_name,
            file=filename,
            width=img.width,
            height=img.height,
            score=score,
            desc_score=desc_score,
            reason=reason or verdict_info,
            saved=saved,
            total=total_now,
            target=args.count,
            inspected=inspected,
            skipped=skipped,
            rejected=rejected,
        )

    try:
        candidate_stream = iter_search_images(
            search_term,
            safesearch=args.safesearch,
            region=args.region,
            extra_queries=extra_queries,
            backends=active_backends,
            max_candidates=args.max_candidates,
        )

        dl_pool = _DaemonPool(dl_workers, name_prefix="dl")
        vl_pool = _DaemonPool(vlm_workers, name_prefix="vlm") if judge is not None else None
        try:
            with httpx.Client(
                timeout=DEFAULT_DOWNLOAD_TIMEOUT,
                headers=DEFAULT_HEADERS,
                limits=httpx.Limits(max_connections=dl_workers * 2, max_keepalive_connections=dl_workers),
            ) as dl_client:
                dl_futures: dict[Future[tuple[DownloadedImage | None, str | None]], tuple[int, ImageCandidate]] = {}
                vl_futures: dict[Future[VLVerdict], tuple[int, ImageCandidate, DownloadedImage]] = {}
                ready_queue: deque[tuple[int, ImageCandidate, DownloadedImage]] = deque()
                stream_exhausted = False
                max_ready_backlog = max(4, vlm_workers * 2)

                def _note_batch_outcome(cand: ImageCandidate, *, kept: bool) -> None:
                    nonlocal batch_key, batch_misses, batch_saved, batch_last_hit_at
                    if not cand.backend or not hasattr(candidate_stream, "skip_current_query"):
                        return
                    key = (cand.backend, cand.search_query)
                    if key != batch_key:
                        batch_key = key
                        batch_misses = 0
                        batch_saved = 0
                        batch_last_hit_at = time.monotonic()
                    if kept:
                        batch_saved += 1
                        batch_misses = 0
                        batch_last_hit_at = time.monotonic()
                        backend_cold_queries[cand.backend] = 0
                        return

                    batch_misses += 1
                    elapsed = time.monotonic() - batch_last_hit_at
                    too_many_misses = batch_misses >= BATCH_MAX_CONSECUTIVE_MISSES
                    stalled = (
                        batch_misses >= BATCH_MIN_TRIED_FOR_STALL
                        and elapsed >= BATCH_MAX_STALL_SECONDS
                    )
                    if not (too_many_misses or stalled):
                        return

                    candidate_stream.skip_current_query()
                    # Drop buffered candidates from the same cold (backend, query) batch.
                    for idx_q in range(len(ready_queue)):
                        entry = ready_queue.popleft()
                        if (entry[1].backend, entry[1].search_query) != key:
                            ready_queue.append(entry)
                    if batch_saved == 0:
                        cold_count = backend_cold_queries.get(cand.backend, 0) + 1
                        backend_cold_queries[cand.backend] = cold_count
                        if cold_count >= BACKEND_MAX_COLD_QUERIES and hasattr(
                            candidate_stream, "skip_current_backend"
                        ):
                            candidate_stream.skip_current_backend(cand.backend)
                            print(
                                f"  Switching away from low-yield source {cand.backend!r} -> trying next source"
                            )
                        elif args.verbose:
                            print(
                                f"  Switching query (low yield on {cand.backend} / {cand.search_query!r})"
                            )
                    elif args.verbose:
                        print(
                            f"  Switching query (cold streak on {cand.backend} / {cand.search_query!r})"
                        )
                    batch_misses = 0
                    batch_last_hit_at = time.monotonic()

                def _fill_downloads() -> None:
                    nonlocal inspected, stream_exhausted, last_seen_backend
                    while (
                        not stream_exhausted
                        and saved < needed
                        and len(dl_futures) < dl_workers
                        and len(ready_queue) + len(vl_futures) < max_ready_backlog
                    ):
                        try:
                            cand = next(candidate_stream)
                        except StopIteration:
                            stream_exhausted = True
                            break
                        if cand.backend and cand.backend != last_seen_backend:
                            if last_seen_backend:
                                print(f"  Switching search source -> {cand.backend}")
                                _emit("log", message=f"Switching search source -> {cand.backend}")
                            last_seen_backend = cand.backend
                            _emit("source", backend=cand.backend)
                        inspected += 1
                        pos = inspected
                        fut = dl_pool.submit(
                            download_candidate,
                            dl_client,
                            cand.url,
                            min_size=args.min_size,
                            allow_grayscale=allow_grayscale,
                        )
                        dl_futures[fut] = (pos, cand)

                def _fill_vlm() -> None:
                    if judge is None or vl_pool is None:
                        return
                    while saved < needed and len(vl_futures) < vlm_workers and ready_queue:
                        pos, cand, img = ready_queue.popleft()
                        dup_reason = _is_duplicate(img)
                        if dup_reason is not None:
                            _record_skip(pos, cand, dup_reason)
                            continue
                        inflight_sha256.add(img.sha256)
                        inflight_dhashes.append(img.dhash)
                        fut = vl_pool.submit(
                            judge.evaluate,
                            img.preview_b64,
                            img.preview_mime,
                            subject=args.query,
                            subject_spec=subject_spec,
                            strict_no_bg=args.no_bg,
                            require_single_item=False if allow_multiple_flag else None,
                            allow_people=True if allow_people_flag else None,
                            orientation_rule=args.orientation,
                            min_score=args.min_score,
                            custom_criteria=args.criteria,
                        )
                        vl_futures[fut] = (pos, cand, img)

                _fill_downloads()
                while saved < needed and not _is_cancelled() and (dl_futures or vl_futures or ready_queue):
                    _fill_vlm()
                    active: list[Future[object]] = list(dl_futures.keys()) + list(vl_futures.keys())
                    if not active:
                        break
                    done, _ = wait(active, timeout=0.5, return_when=FIRST_COMPLETED)
                    if _is_cancelled():
                        interrupted = True
                        break
                    if not done:
                        continue

                    for fut in done:
                        if fut in dl_futures:
                            pos, cand = dl_futures.pop(fut)
                            img, skip_reason = fut.result()
                            if img is None:
                                _record_skip(pos, cand, skip_reason or "download failed")
                                _note_batch_outcome(cand, kept=False)
                                continue
                            dup_reason = _is_duplicate(img)
                            if dup_reason is not None:
                                _record_skip(pos, cand, dup_reason)
                                _note_batch_outcome(cand, kept=False)
                                continue
                            if judge is None:
                                if saved < needed:
                                    _save_approved(pos, cand, img, f"{img.width}x{img.height}")
                                    _note_batch_outcome(cand, kept=True)
                            else:
                                ready_queue.append((pos, cand, img))
                        elif fut in vl_futures:
                            pos, cand, img = vl_futures.pop(fut)
                            inflight_sha256.discard(img.sha256)
                            try:
                                inflight_dhashes.remove(img.dhash)
                            except ValueError:
                                pass
                            try:
                                verdict = fut.result()
                            except VLMConnectionError as exc:
                                print(f"\nError communicating with VLM: {exc}", file=sys.stderr)
                                return 1

                            if verdict.refused:
                                refusal_streak += 1
                            else:
                                refusal_streak = 0

                            if refusal_streak >= 3:
                                print(
                                    "\nWarning: The local model refused 3 consecutive images. "
                                    "Use an uncensored/abliterated VL checkpoint such as "
                                    "'huihui_ai/qwen3-vl-abliterated:8b-instruct' in Ollama.",
                                    file=sys.stderr,
                                )
                                refusal_streak = 0

                            if not verdict.accepted:
                                rejected += 1
                                flags = _format_reject_flags(verdict)
                                desc_part = (
                                    f", desc={verdict.desc_score}/10"
                                    if subject_spec.user_description
                                    else ""
                                )
                                if args.verbose:
                                    print(
                                        f"  [{pos}] REJECT ({flags}, score={verdict.score}/10{desc_part}) - {verdict.reason}"
                                    )
                                if args.save_report:
                                    report_entries.append(
                                        {
                                            "url": cand.url,
                                            "status": "rejected",
                                            "flags": flags,
                                            "score": verdict.score,
                                            "desc_score": verdict.desc_score,
                                            "reason": verdict.reason,
                                        }
                                    )
                                if save_rejected:
                                    rejected_dir = target_dir / "_rejected"
                                    rejected_dir.mkdir(parents=True, exist_ok=True)
                                    rej_name = f"rej_{img.sha256[:12]}{img.extension}"
                                    rej_path = rejected_dir / rej_name
                                    if not rej_path.exists():
                                        rej_path.write_bytes(img.raw_bytes)
                                    meta_path = rejected_dir / "_meta.json"
                                    meta_map: dict[str, Any] = {}
                                    if meta_path.is_file():
                                        try:
                                            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                                            if isinstance(raw_meta, dict):
                                                meta_map = raw_meta
                                        except (OSError, json.JSONDecodeError):
                                            pass
                                    meta_map[rej_name] = {
                                        "url": cand.url,
                                        "flags": flags,
                                        "score": verdict.score,
                                        "desc_score": verdict.desc_score,
                                        "reason": verdict.reason,
                                        "width": img.width,
                                        "height": img.height,
                                        "search_query": cand.search_query,
                                        "backend": cand.backend,
                                    }
                                    meta_path.write_text(
                                        json.dumps(meta_map, indent=2), encoding="utf-8"
                                    )
                                    _emit(
                                        "rejected_saved",
                                        folder=folder_name,
                                        file=rej_name,
                                        url=f"/rejected/{folder_name}/{rej_name}",
                                        flags=flags,
                                        score=verdict.score,
                                        desc_score=verdict.desc_score,
                                        reason=verdict.reason,
                                        width=img.width,
                                        height=img.height,
                                    )
                                _emit(
                                    "stats",
                                    inspected=inspected,
                                    skipped=skipped,
                                    rejected=rejected,
                                    saved=saved,
                                    total=existing_count + saved,
                                    target=args.count,
                                    log=f"[{pos}] REJECT ({flags}, score={verdict.score}/10{desc_part}) - {verdict.reason}",
                                )
                                _note_batch_outcome(cand, kept=False)
                                continue

                            if saved < needed and not _is_cancelled():
                                desc_part = (
                                    f", desc={verdict.desc_score}/10"
                                    if subject_spec.user_description
                                    else ""
                                )
                                verdict_info = f"score={verdict.score}/10{desc_part} - {verdict.reason}"
                                _save_approved(
                                    pos,
                                    cand,
                                    img,
                                    verdict_info,
                                    score=verdict.score,
                                    desc_score=verdict.desc_score if subject_spec.user_description else None,
                                    reason=verdict.reason,
                                )
                                _note_batch_outcome(cand, kept=True)

                    if saved < needed and not _is_cancelled():
                        _fill_vlm()
                        _fill_downloads()
        finally:
            dl_pool.shutdown()
            if vl_pool is not None:
                vl_pool.shutdown()
    except KeyboardInterrupt:
        interrupted = True
    except SearchBackendError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        _emit("error", message=str(exc))
        return 1
    finally:
        _cleanup_judge()

    if args.save_report:
        (target_dir / "_report.json").write_text(
            json.dumps(report_entries, indent=2), encoding="utf-8"
        )

    total_final = existing_count + saved
    if interrupted or _is_cancelled():
        print(
            f"\nInterrupted: saved {saved} new image(s) "
            f"(checked {inspected}: {skipped} skipped, {rejected} rejected). "
            f"{target_dir}/ now has {total_final}/{args.count} images."
        )
        _emit(
            "done",
            cancelled=True,
            saved=saved,
            total=total_final,
            target=args.count,
            inspected=inspected,
            skipped=skipped,
            rejected=rejected,
        )
        return 130

    if inspected == 0:
        print("No candidate images returned by search.", file=sys.stderr)
        _emit("error", message="No candidate images returned by search.")
        return 1

    print(
        f"\nDone: saved {saved} new image(s) "
        f"(checked {inspected}: {skipped} skipped, {rejected} rejected). "
        f"{target_dir}/ now has {total_final}/{args.count} images."
    )
    if total_final < args.count:
        print(
            "Stopped because no more candidate images could be found before reaching target count.",
            file=sys.stderr,
        )
    _emit(
        "done",
        cancelled=False,
        saved=saved,
        total=total_final,
        target=args.count,
        inspected=inspected,
        skipped=skipped,
        rejected=rejected,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(argv))
    if args.gui:
        from .gui import launch_gui

        return launch_gui(
            out_dir=args.out_dir,
            api_base=args.api_base,
            api_key=args.api_key,
            port=args.port,
            open_browser=not args.no_browser,
        )
    if args.ban is not None:
        return run_ban_command(args)
    if not args.query:
        parser.error("query is required (or pass --gui or -ban <folder> <numbers...>).")
    return run_pipeline(args)


def main_gui(argv: Sequence[str] | None = None) -> int:
    """Console entry point for ``ref-finder-gui``."""
    return main(["--gui", *_normalize_argv(argv)])
