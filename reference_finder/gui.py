"""Zero-dependency local Web GUI for ReferenceFinder (127.0.0.1 only)."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import queue
import threading
from typing import Any
from urllib.parse import unquote, urlparse
import webbrowser

import httpx
from PIL import Image

from .favorites import load_favorite_filenames, remove_favorite, toggle_favorite
from .banlist import (
    IMAGE_EXTENSIONS,
    ban_image_file,
    clear_ban_list,
    extract_image_index,
    load_banned_entries,
)
from .cli import build_parser, run_pipeline, slugify_folder_name
from .llm_utils import (
    DEFAULT_VL_MODEL,
    detect_gpu_vram,
    is_local_url,
    ollama_root_url,
    recommend_vlm_workers,
)


def _safe_child(base_dir: Path, *parts: str) -> Path | None:
    """Resolve ``base_dir / parts`` and ensure it stays strictly inside ``base_dir``."""
    base_resolved = base_dir.resolve()
    try:
        candidate = base_resolved.joinpath(*parts).resolve()
        candidate.relative_to(base_resolved)
    except (ValueError, OSError):
        return None
    if candidate == base_resolved:
        return None
    return candidate


def _query_ollama_ps(api_base: str) -> tuple[bool, list[str]]:
    """Return ``(ollama_reachable, loaded_model_names)`` with a short timeout."""
    root = ollama_root_url(api_base)
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(f"{root}/api/ps")
            if resp.status_code >= 400:
                return False, []
            payload = resp.json()
            models = payload.get("models") or []
            names = [str(m.get("name")) for m in models if isinstance(m, dict) and m.get("name")]
            return True, names
    except Exception:
        return False, []


class GUIState:
    """Thread-safe controller bridging the HTTP server and ReferenceFinder's pipeline."""

    def __init__(
        self,
        *,
        out_dir: Path = Path("images"),
        api_base: str = "http://localhost:11434/v1",
        api_key: str = "local",
    ) -> None:
        self.out_dir = out_dir
        self.api_base = api_base
        self.api_key = api_key
        self._lock = threading.Lock()
        self._running = False
        self._active_folder: str | None = None
        self._cancel_event: threading.Event | None = None
        self._subscribers: list[queue.SimpleQueue[dict[str, Any]]] = []
        self._last_spec: dict[str, Any] | None = None
        self._last_stats: dict[str, Any] = {}
        self._active_source: str = ""

    def subscribe(self) -> queue.SimpleQueue[dict[str, Any]]:
        q: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.SimpleQueue[dict[str, Any]]) -> None:
        with self._lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def broadcast(self, event: dict[str, Any]) -> None:
        with self._lock:
            etype = event.get("type")
            if etype == "spec":
                self._last_spec = dict(event)
            elif etype == "source":
                self._active_source = str(event.get("backend") or "")
            elif etype in {"stats", "saved", "done"}:
                self._last_stats = {
                    k: event[k]
                    for k in ("inspected", "skipped", "rejected", "saved", "total", "target")
                    if k in event
                }
            subs = list(self._subscribers)
        for q in subs:
            q.put(event)

    def get_status(self) -> dict[str, Any]:
        vram = detect_gpu_vram()
        is_local = is_local_url(self.api_base)
        rec_workers = recommend_vlm_workers(vram, is_local=is_local)
        ollama_ok, loaded_models = _query_ollama_ps(self.api_base)
        with self._lock:
            running = self._running
            active_folder = self._active_folder
            last_spec = self._last_spec
            last_stats = dict(self._last_stats)
            active_source = self._active_source
        return {
            "vram": (
                {
                    "total_mb": vram.total_mb,
                    "used_mb": vram.used_mb,
                    "free_mb": vram.free_mb,
                    "source": vram.source,
                }
                if vram is not None
                else None
            ),
            "recommended_workers": rec_workers,
            "ollama_running": ollama_ok,
            "loaded_models": loaded_models,
            "default_model": DEFAULT_VL_MODEL,
            "api_base": self.api_base,
            "out_dir": str(self.out_dir),
            "running": running,
            "active_folder": active_folder,
            "active_source": active_source,
            "last_spec": last_spec,
            "last_stats": last_stats,
        }

    def list_folders(self) -> list[dict[str, Any]]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        folders: list[dict[str, Any]] = []
        for entry in sorted(self.out_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            img_count = sum(
                1
                for p in entry.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            banned_count = len(load_banned_entries(entry))
            starred_count = len(load_favorite_filenames(entry))
            folders.append(
                {
                    "name": entry.name,
                    "image_count": img_count,
                    "banned_count": banned_count,
                    "starred_count": starred_count,
                }
            )
        return folders

    def list_folder_images(self, folder_name: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None

        report_by_file: dict[str, dict[str, Any]] = {}
        report_path = folder / "_report.json"
        if report_path.is_file():
            try:
                raw_report = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(raw_report, list):
                    for item in raw_report:
                        if isinstance(item, dict) and item.get("status") == "kept" and item.get("file"):
                            report_by_file[str(item["file"])] = item
            except (OSError, json.JSONDecodeError):
                pass

        starred_set = load_favorite_filenames(folder)
        images: list[dict[str, Any]] = []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            width = height = None
            rep = report_by_file.get(path.name) or {}
            if isinstance(rep.get("width"), int) and isinstance(rep.get("height"), int):
                width, height = rep["width"], rep["height"]
            else:
                try:
                    with Image.open(path) as im:
                        width, height = im.size
                except Exception:
                    pass
            try:
                size_bytes = path.stat().st_size
            except OSError:
                continue
            images.append(
                {
                    "file": path.name,
                    "index": extract_image_index(path),
                    "url": f"/images/{folder_name}/{path.name}",
                    "width": width,
                    "height": height,
                    "size_bytes": size_bytes,
                    "score": rep.get("score"),
                    "desc_score": rep.get("desc_score"),
                    "reason": rep.get("reason") or rep.get("info") or "",
                    "starred": path.name in starred_set,
                }
            )
        rejected_dir = folder / "_rejected"
        rejected_count = (
            sum(
                1
                for p in rejected_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if rejected_dir.is_dir()
            else 0
        )
        return {
            "folder": folder_name,
            "images": images,
            "banned_count": len(load_banned_entries(folder)),
            "starred_count": sum(1 for x in images if x["starred"]),
            "rejected_count": rejected_count,
        }

    def list_rejected_images(self, folder_name: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        rejected_dir = folder / "_rejected"
        if not rejected_dir.is_dir():
            return {"folder": folder_name, "images": []}

        meta_map: dict[str, dict[str, Any]] = {}
        meta_path = rejected_dir / "_meta.json"
        if meta_path.is_file():
            try:
                raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw_meta, dict):
                    meta_map = raw_meta
            except (OSError, json.JSONDecodeError):
                pass

        files = [
            p
            for p in rejected_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        images: list[dict[str, Any]] = []
        for path in files:
            meta = meta_map.get(path.name, {})
            if not isinstance(meta, dict):
                meta = {}
            width, height = meta.get("width"), meta.get("height")
            if not isinstance(width, int) or not isinstance(height, int):
                try:
                    with Image.open(path) as im:
                        width, height = im.size
                except Exception:
                    width, height = None, None
            try:
                size_bytes = path.stat().st_size
            except OSError:
                continue
            images.append(
                {
                    "file": path.name,
                    "url": f"/rejected/{folder_name}/{path.name}",
                    "width": width,
                    "height": height,
                    "size_bytes": size_bytes,
                    "flags": meta.get("flags") or "",
                    "score": meta.get("score"),
                    "desc_score": meta.get("desc_score"),
                    "reason": meta.get("reason") or "",
                }
            )
        return {"folder": folder_name, "images": images}

    def import_rejected_image(self, folder_name: str, filename: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        rejected_dir = folder / "_rejected"
        rej_path = _safe_child(rejected_dir, filename)
        if rej_path is None or not rej_path.is_file() or rej_path.suffix.lower() not in IMAGE_EXTENSIONS:
            return None

        idx = (
            max(
                (
                    extract_image_index(p) or 0
                    for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ),
                default=0,
            )
            + 1
        )
        new_name = f"{idx:03d}{rej_path.suffix.lower()}"
        dest_path = folder / new_name
        rej_path.replace(dest_path)

        meta_path = rejected_dir / "_meta.json"
        if meta_path.is_file():
            try:
                raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw_meta, dict) and filename in raw_meta:
                    raw_meta.pop(filename, None)
                    meta_path.write_text(json.dumps(raw_meta, indent=2), encoding="utf-8")
            except (OSError, json.JSONDecodeError):
                pass

        results_count = sum(
            1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        rejected_count = sum(
            1 for p in rejected_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.broadcast(
            {
                "type": "log",
                "message": f"Imported rejected image {filename} -> {folder_name}/{new_name}.",
            }
        )
        return {
            "imported": new_name,
            "folder": folder_name,
            "results_count": results_count,
            "rejected_count": rejected_count,
        }

    def clear_folder(self, folder_name: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        deleted = 0
        for path in list(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                path.unlink(missing_ok=True)
                deleted += 1
        fav_path = folder / "_favorites.json"
        if fav_path.is_file():
            fav_path.unlink(missing_ok=True)
        self.broadcast(
            {
                "type": "log",
                "message": f"Cleared {deleted} result image(s) from {folder_name}/.",
            }
        )
        return {"folder": folder_name, "deleted": deleted, "remaining": 0}

    def clear_rejected(self, folder_name: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        rejected_dir = folder / "_rejected"
        deleted = 0
        if rejected_dir.is_dir():
            for path in list(rejected_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    path.unlink(missing_ok=True)
                    deleted += 1
            meta_path = rejected_dir / "_meta.json"
            if meta_path.is_file():
                meta_path.unlink(missing_ok=True)
        self.broadcast(
            {
                "type": "log",
                "message": f"Cleared {deleted} rejected image(s) from {folder_name}/.",
            }
        )
        return {"folder": folder_name, "deleted": deleted, "rejected_count": 0}

    def ban_image(self, folder_name: str, filename: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        img_path = _safe_child(folder, filename)
        if img_path is None or not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            return None
        record = ban_image_file(img_path, folder=folder)
        remove_favorite(folder, filename)
        remaining = sum(
            1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        banned_count = len(load_banned_entries(folder))
        self.broadcast(
            {
                "type": "log",
                "message": f"Banned & deleted {folder_name}/{filename} ({banned_count} banned total).",
            }
        )
        return {
            "banned": record,
            "folder": folder_name,
            "remaining": remaining,
            "banned_count": banned_count,
        }

    def delete_image(self, folder_name: str, filename: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        img_path = _safe_child(folder, filename)
        if img_path is None or not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            return None
        img_path.unlink(missing_ok=True)
        remove_favorite(folder, filename)
        remaining = sum(
            1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        return {"deleted": filename, "folder": folder_name, "remaining": remaining}

    def clear_bans(self, folder_name: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        cleared = clear_ban_list(folder)
        return {"folder": folder_name, "cleared": cleared, "banned_count": 0}

    def toggle_favorite(self, folder_name: str, filename: str) -> dict[str, Any] | None:
        folder = _safe_child(self.out_dir, folder_name)
        if folder is None or not folder.is_dir():
            return None
        img_path = _safe_child(folder, filename)
        if img_path is None or not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            return None
        meta: dict[str, Any] = {}
        report_path = folder / "_report.json"
        if report_path.is_file():
            try:
                raw_report = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(raw_report, list):
                    for item in raw_report:
                        if isinstance(item, dict) and item.get("file") == filename:
                            meta = item
                            break
            except (OSError, json.JSONDecodeError):
                pass
        is_starred, _entries = toggle_favorite(folder, filename, meta=meta)
        starred_count = len(load_favorite_filenames(folder))
        self.broadcast(
            {
                "type": "log",
                "message": (
                    f"Starred {folder_name}/{filename} as great ({starred_count} starred)."
                    if is_starred
                    else f"Removed star from {folder_name}/{filename} ({starred_count} starred)."
                ),
            }
        )
        return {
            "folder": folder_name,
            "filename": filename,
            "starred": is_starred,
            "starred_count": starred_count,
        }

    def start_run(self, payload: dict[str, Any]) -> tuple[bool, str, str | None]:
        query = str(payload.get("query") or "").strip()
        if not query:
            return False, "Subject / query is required.", None

        with self._lock:
            if self._running:
                return False, "A search is already running. Stop it first.", None
            self._running = True
            self._cancel_event = threading.Event()
            self._last_spec = None
            self._last_stats = {}
            self._active_source = ""

        folder_override = str(payload.get("folder") or "").strip() or None
        folder_name = folder_override or slugify_folder_name(query)
        with self._lock:
            self._active_folder = folder_name

        argv: list[str] = [
            query,
            "-n",
            str(max(1, int(payload.get("count") or 20))),
            "-o",
            str(self.out_dir),
            "--api-base",
            self.api_base,
            "--api-key",
            self.api_key,
        ]
        if folder_override:
            argv.extend(["--folder", folder_override])
        desc = str(payload.get("description") or "").strip()
        if desc:
            argv.extend(["-d", desc])
        mode = str(payload.get("mode") or "auto").strip().lower()
        if mode == "scene":
            argv.append("--scene")
        gender = str(payload.get("gender") or "female").strip()
        if gender:
            argv.extend(["-g", gender])
        if payload.get("no_bg"):
            argv.append("--no-bg")
        if payload.get("clean_existing"):
            argv.append("--clean-existing")
        excl = str(payload.get("exclude") or "").strip()
        if excl:
            argv.extend(["--exclude", excl])
        model = str(payload.get("model") or "").strip()
        if model:
            argv.extend(["--model", model])
        workers = payload.get("workers")
        if workers not in (None, "", "auto"):
            argv.extend(["-j", str(int(workers))])
        if payload.get("min_score") is not None:
            argv.extend(["--min-score", str(int(payload["min_score"]))])
        if payload.get("min_size") is not None:
            argv.extend(["--min-size", str(int(payload["min_size"]))])
        safesearch = str(payload.get("safesearch") or "off").strip().lower()
        if safesearch in {"off", "moderate", "on"}:
            argv.extend(["--safesearch", safesearch])
        if payload.get("nsfw_real") or payload.get("nsfw"):
            argv.append("--nsfw")
        if payload.get("nsfw_illustrated") or payload.get("nsfw_art"):
            argv.append("--nsfw-art")
        if payload.get("allow_multiple"):
            argv.append("--allow-multiple")
        if payload.get("allow_people"):
            argv.append("--allow-people")
        if payload.get("keep_loaded"):
            argv.append("--keep-loaded")
        if payload.get("save_report", True):
            argv.append("--save-report")

        try:
            args = build_parser().parse_args(argv)
        except SystemExit:
            with self._lock:
                self._running = False
                self._cancel_event = None
            return False, "Invalid run parameters.", None

        cancel_ev = self._cancel_event

        def _worker() -> None:
            try:
                run_pipeline(args, on_event=self.broadcast, cancel_event=cancel_ev, save_rejected=True)
            except Exception as exc:
                self.broadcast({"type": "error", "message": str(exc)})
            finally:
                with self._lock:
                    self._running = False
                    self._cancel_event = None
                self.broadcast({"type": "idle", "folder": folder_name})

        thread = threading.Thread(target=_worker, name="gui-pipeline", daemon=True)
        thread.start()
        return True, f"Started search for {query!r} into {folder_name}/.", folder_name

    def stop_run(self) -> bool:
        with self._lock:
            if not self._running or self._cancel_event is None:
                return False
            self._cancel_event.set()
            return True


def _make_handler(state: GUIState) -> type[BaseHTTPRequestHandler]:
    class ReferenceFinderHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return None
            raw = self.rfile.read(max(0, length))
            if not raw:
                return {}
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                body = GUI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/status":
                self._send_json(state.get_status())
                return

            if path == "/api/folders":
                self._send_json({"folders": state.list_folders()})
                return

            if path == "/api/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = state.subscribe()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        try:
                            event = q.get(timeout=15.0)
                            chunk = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    state.unsubscribe(q)
                return

            if path.startswith("/api/folders/") and path.endswith("/images"):
                folder_name = unquote(path[len("/api/folders/") : -len("/images")]).strip("/")
                data = state.list_folder_images(folder_name)
                if data is None:
                    self._send_json({"error": "Folder not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(data)
                return

            if path.startswith("/api/folders/") and path.endswith("/rejected"):
                folder_name = unquote(path[len("/api/folders/") : -len("/rejected")]).strip("/")
                data = state.list_rejected_images(folder_name)
                if data is None:
                    self._send_json({"error": "Folder not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(data)
                return

            if path.startswith("/rejected/"):
                rel = unquote(path[len("/rejected/") :]).lstrip("/")
                parts = [p for p in rel.split("/") if p]
                if len(parts) != 2:
                    self._send_json({"error": "Invalid image path"}, HTTPStatus.BAD_REQUEST)
                    return
                img_path = _safe_child(state.out_dir, parts[0], "_rejected", parts[1])
                if img_path is None or not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    self._send_json({"error": "Image not found"}, HTTPStatus.NOT_FOUND)
                    return
                raw = img_path.read_bytes()
                mime, _ = mimetypes.guess_type(img_path.name)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "public, max-age=30")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path.startswith("/images/"):
                rel = unquote(path[len("/images/") :]).lstrip("/")
                parts = [p for p in rel.split("/") if p]
                if len(parts) != 2:
                    self._send_json({"error": "Invalid image path"}, HTTPStatus.BAD_REQUEST)
                    return
                img_path = _safe_child(state.out_dir, parts[0], parts[1])
                if img_path is None or not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    self._send_json({"error": "Image not found"}, HTTPStatus.NOT_FOUND)
                    return
                raw = img_path.read_bytes()
                mime, _ = mimetypes.guess_type(img_path.name)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "public, max-age=30")
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path

            if path == "/api/run":
                payload = self._read_json_body()
                if payload is None:
                    self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                    return
                ok, msg, folder = state.start_run(payload)
                status = HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT
                self._send_json({"ok": ok, "message": msg, "folder": folder}, status)
                return

            if path == "/api/stop":
                stopped = state.stop_run()
                self._send_json({"ok": stopped, "message": "Stopping..." if stopped else "No active run."})
                return

            if path.startswith("/api/folders/") and path.endswith("/ban"):
                folder_name = unquote(path[len("/api/folders/") : -len("/ban")]).strip("/")
                payload = self._read_json_body() or {}
                filename = str(payload.get("filename") or "").strip()
                result = state.ban_image(folder_name, filename) if filename else None
                if result is None:
                    self._send_json({"error": "Image not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(result)
                return

            if path.startswith("/api/folders/") and path.endswith("/rejected/import"):
                folder_name = unquote(path[len("/api/folders/") : -len("/rejected/import")]).strip("/")
                payload = self._read_json_body() or {}
                filename = str(payload.get("filename") or "").strip()
                result = state.import_rejected_image(folder_name, filename) if filename else None
                if result is None:
                    self._send_json({"error": "Rejected image not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(result)
                return

            if path.startswith("/api/folders/") and path.endswith("/rejected/clear"):
                folder_name = unquote(path[len("/api/folders/") : -len("/rejected/clear")]).strip("/")
                result = state.clear_rejected(folder_name)
                if result is None:
                    self._send_json({"error": "Folder not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(result)
                return

            if path.startswith("/api/folders/") and path.endswith("/clear"):
                folder_name = unquote(path[len("/api/folders/") : -len("/clear")]).strip("/")
                result = state.clear_folder(folder_name)
                if result is None:
                    self._send_json({"error": "Folder not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(result)
                return

            if path.startswith("/api/folders/") and path.endswith("/delete"):
                folder_name = unquote(path[len("/api/folders/") : -len("/delete")]).strip("/")
                payload = self._read_json_body() or {}
                filename = str(payload.get("filename") or "").strip()
                result = state.delete_image(folder_name, filename) if filename else None
                if result is None:
                    self._send_json({"error": "Image not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(result)
                return

            if path.startswith("/api/folders/") and path.endswith("/clear-bans"):
                folder_name = unquote(path[len("/api/folders/") : -len("/clear-bans")]).strip("/")
                result = state.clear_bans(folder_name)
                if result is None:
                    self._send_json({"error": "Folder not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(result)
                return

            if path.startswith("/api/folders/") and path.endswith("/favorite"):
                folder_name = unquote(path[len("/api/folders/") : -len("/favorite")]).strip("/")
                payload = self._read_json_body() or {}
                filename = str(payload.get("filename") or "").strip()
                result = state.toggle_favorite(folder_name, filename) if filename else None
                if result is None:
                    self._send_json({"error": "Image not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(result)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ReferenceFinderHandler


def create_gui_server(
    *,
    out_dir: Path = Path("images"),
    api_base: str = "http://localhost:11434/v1",
    api_key: str = "local",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, GUIState]:
    """Create a configured localhost ``ThreadingHTTPServer`` and its ``GUIState``."""
    state = GUIState(out_dir=out_dir, api_base=api_base, api_key=api_key)
    handler = _make_handler(state)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server, state


def launch_gui(
    *,
    out_dir: Path = Path("images"),
    api_base: str = "http://localhost:11434/v1",
    api_key: str = "local",
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    """Start the local Web GUI server on ``127.0.0.1`` and block until Ctrl+C."""
    server, state = create_gui_server(
        out_dir=out_dir,
        api_base=api_base,
        api_key=api_key,
        host=host,
        port=port,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"ReferenceFinder Web GUI running at {url} (saving into {out_dir}/)")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Web GUI...")
        state.stop_run()
    finally:
        server.server_close()
    return 0


GUI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ReferenceFinder</title>
  <style>
    :root {
      --bg: #0f1117;
      --card: #171a23;
      --card-alt: #12151d;
      --border: #2a2f3d;
      --fg: #edf0f7;
      --muted: #939db2;
      --primary: #4f8cff;
      --primary-fg: #ffffff;
      --secondary: #222736;
      --success: #34d399;
      --warning: #fbbf24;
      --error: #f87171;
      --radius: 12px;
      --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    html.light {
      --bg: #f4f6fa;
      --card: #ffffff;
      --card-alt: #f8f9fc;
      --border: #dce1eb;
      --fg: #151923;
      --muted: #5c6578;
      --primary: #2563eb;
      --primary-fg: #ffffff;
      --secondary: #eef1f7;
      --success: #059669;
      --warning: #d97706;
      --error: #dc2626;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; padding: 0;
      background: var(--bg); color: var(--fg);
      font-family: var(--font); font-size: 14px; line-height: 1.45;
    }
    .container { max-width: 1320px; margin: 0 auto; padding: 18px 20px 36px; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; padding-bottom: 14px; margin-bottom: 18px; border-bottom: 1px solid var(--border);
    }
    .brand { display: flex; align-items: center; gap: 11px; }
    .logo {
      width: 36px; height: 36px; border-radius: 9px; background: var(--primary);
      color: var(--primary-fg); display: flex; align-items: center; justify-content: center;
      font-weight: 700; font-size: 14px; flex-shrink: 0;
    }
    .title { font-size: 16px; font-weight: 650; margin: 0; }
    .subtitle { font-size: 12px; color: var(--muted); margin: 2px 0 0; }
    .mono { font-family: var(--mono); }
    .status-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 12px; }
    .pill {
      display: inline-flex; align-items: center; gap: 7px; padding: 6px 10px;
      border-radius: 8px; background: var(--card); border: 1px solid var(--border);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); flex-shrink: 0; }
    .dot.ok { background: var(--success); }
    .dot.warn { background: var(--warning); }
    .dot.run { background: var(--primary); animation: pulse 1.2s infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
    .vram-bar-mini {
      width: 64px; height: 6px; border-radius: 99px; background: var(--card-alt);
      border: 1px solid var(--border); overflow: hidden;
    }
    .vram-bar-fill { height: 100%; background: var(--primary); transition: width .35s ease; }

    .layout { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 18px; align-items: start; }
    @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }

    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 16px;
    }
    .section-label {
      font-size: 11px; font-weight: 650; letter-spacing: .06em; text-transform: uppercase;
      color: var(--muted); margin: 0 0 10px;
    }
    .folder-list { display: flex; flex-direction: column; gap: 6px; max-height: 55vh; overflow-y: auto; }
    .folder-btn {
      width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 8px;
      padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--card-alt); color: var(--fg); cursor: pointer; font-size: 12px; text-align: left;
    }
    .folder-btn:hover { border-color: var(--primary); }
    .folder-btn.active { background: var(--primary); color: var(--primary-fg); border-color: transparent; font-weight: 600; }
    .folder-badges { display: flex; gap: 6px; font-family: var(--mono); font-size: 11px; opacity: .9; }

    .stack { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
    .grid-form { display: grid; grid-template-columns: 5fr 5fr 2fr; gap: 10px; }
    @media (max-width: 720px) { .grid-form { grid-template-columns: 1fr; } }
    .field { display: flex; flex-direction: column; gap: 4px; }
    .field label { font-size: 12px; color: var(--muted); font-weight: 500; }
    input[type="text"], input[type="number"], select {
      width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--card-alt); color: var(--fg); font-size: 13px; font-family: inherit;
    }
    input:focus, select:focus { outline: 2px solid var(--primary); outline-offset: -1px; }

    .controls-row {
      display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
      gap: 10px; margin-top: 12px;
    }
    .controls-group { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 10px; }
    .segmented {
      display: inline-flex; padding: 2px; border-radius: 8px;
      background: var(--card-alt); border: 1px solid var(--border);
    }
    .seg-btn {
      border: 0; background: transparent; color: var(--muted); padding: 6px 11px;
      border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .seg-btn.active { background: var(--primary); color: var(--primary-fg); }

    .btn {
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      padding: 8px 13px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--secondary); color: var(--fg); font-size: 12px; font-weight: 600;
      cursor: pointer; white-space: nowrap;
    }
    .btn:hover { opacity: .9; }
    .btn:disabled { opacity: .5; cursor: not-allowed; }
    .btn-primary { background: var(--primary); color: var(--primary-fg); border-color: transparent; }
    .btn-danger { background: var(--error); color: #ffffff; border-color: transparent; }
    .btn-sm { padding: 5px 9px; font-size: 11px; }

    .check-pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 7px 10px;
      border-radius: 8px; background: var(--card-alt); border: 1px solid var(--border);
      font-size: 12px; cursor: pointer; user-select: none;
    }

    .drawer {
      margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 12px;
    }
    .hidden { display: none !important; }
    .adv-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
    @media (max-width: 760px) { .adv-grid { grid-template-columns: 1fr; } }
    .cli-box {
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      padding: 8px 10px; border-radius: 8px; background: var(--card-alt); border: 1px solid var(--border);
    }
    .cli-box code { font-family: var(--mono); font-size: 12px; overflow-x: auto; white-space: nowrap; color: var(--fg); }

    .progress-track {
      width: 100%; height: 8px; border-radius: 99px; background: var(--card-alt);
      border: 1px solid var(--border); overflow: hidden; margin: 10px 0;
    }
    .progress-fill { height: 100%; background: var(--primary); transition: width .25s ease; }
    .spec-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; font-size: 12px; }
    @media (max-width: 720px) { .spec-grid { grid-template-columns: 1fr; } }
    .spec-box {
      padding: 9px 10px; border-radius: 8px; background: var(--card-alt); border: 1px solid var(--border);
    }
    .spec-box .k { color: var(--muted); font-size: 11px; margin-bottom: 2px; }
    .log-box {
      margin-top: 10px; padding: 10px; border-radius: 8px; background: var(--card-alt);
      border: 1px solid var(--border); font-family: var(--mono); font-size: 11px;
      color: var(--muted); max-height: 160px; overflow-y: auto; white-space: pre-wrap;
    }

    .gallery-header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    }
    .gallery-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 12px;
    }
    .img-card {
      background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
      overflow: hidden; display: flex; flex-direction: column; position: relative;
    }
    .img-wrap {
      aspect-ratio: 1 / 1; background: var(--card-alt); position: relative;
      overflow: hidden; cursor: pointer; display: flex; align-items: center; justify-content: center;
    }
    .img-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .badge-tl {
      position: absolute; top: 8px; left: 8px; font-family: var(--mono); font-size: 11px;
      padding: 2px 6px; border-radius: 6px; background: rgba(15,17,23,0.82); color: #fff;
    }
    .ban-btn-card {
      position: absolute; top: 8px; right: 8px; padding: 4px 8px; border-radius: 6px;
      border: 0; background: var(--error); color: #fff; font-size: 11px; font-weight: 700;
      cursor: pointer; opacity: .92;
    }
    .ban-btn-card:hover { opacity: 1; }
    .star-btn-card {
      position: absolute; bottom: 8px; right: 8px; padding: 3px 7px; border-radius: 6px;
      border: 1px solid rgba(255,255,255,0.2); background: rgba(15,17,23,0.82); color: #cbd5e1;
      font-size: 13px; line-height: 1.1; cursor: pointer; opacity: 0.78;
    }
    .img-card:hover .star-btn-card, .star-btn-card.is-starred { opacity: 1; }
    .star-btn-card.is-starred { color: var(--warning); border-color: var(--warning); }
    .img-card.is-starred { border-color: var(--warning); }
    #lb-star.is-starred { color: var(--warning); border-color: var(--warning); }
    .lb-hotkeys {
      padding: 8px 16px; border-top: 1px solid var(--border); background: var(--card-alt);
      color: var(--muted); font-size: 11px; display: flex; flex-wrap: wrap; gap: 10px;
      align-items: center; justify-content: center;
    }
    .lb-hotkeys kbd {
      font-family: var(--mono); font-size: 11px; padding: 1px 6px; border-radius: 5px;
      border: 1px solid var(--border); background: var(--card); color: var(--fg);
    }
    .img-meta { padding: 9px 10px; font-size: 11px; display: flex; flex-direction: column; gap: 3px; }
    .img-meta-top { display: flex; justify-content: space-between; gap: 6px; font-family: var(--mono); }
    .img-reason { color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

    .modal-bg {
      position: fixed; inset: 0; background: rgba(0,0,0,0.78); z-index: 50;
      display: flex; align-items: center; justify-content: center; padding: 16px;
    }
    .modal {
      background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
      max-width: 820px; width: 100%; max-height: 92vh; display: flex; flex-direction: column; overflow: hidden;
    }
    .modal-head, .modal-foot {
      padding: 12px 16px; display: flex; align-items: center; justify-content: space-between; gap: 10px;
      border-bottom: 1px solid var(--border);
    }
    .modal-foot { border-bottom: 0; border-top: 1px solid var(--border); flex-wrap: wrap; }
    .modal-body {
      background: var(--card-alt); display: flex; align-items: center; justify-content: center;
      overflow: auto; padding: 14px 56px; flex: 1; position: relative; min-height: 260px;
    }
    .modal-body img { max-width: 100%; max-height: 68vh; object-fit: contain; }
    .lb-nav {
      position: absolute; top: 50%; transform: translateY(-50%);
      width: 40px; height: 56px; border-radius: 10px;
      border: 1px solid var(--border); background: rgba(15, 17, 23, 0.72); color: #fff;
      font-size: 22px; line-height: 1; cursor: pointer;
      display: flex; align-items: center; justify-content: center;
      transition: background .15s ease, opacity .15s ease;
      user-select: none;
    }
    .lb-nav:hover:not(:disabled) { background: var(--primary); border-color: var(--primary); }
    .lb-nav:disabled { opacity: 0.28; cursor: not-allowed; }
    .lb-prev { left: 10px; }
    .lb-next { right: 10px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <div class="logo">RF</div>
        <div>
          <h1 class="title">ReferenceFinder</h1>
          <p class="subtitle">Local VLM curation · <span id="header-folder" class="mono">./images/</span></p>
        </div>
      </div>
      <div class="status-bar">
        <div class="pill" title="Auto-refreshes every 2.5 seconds">
          <span id="ollama-dot" class="dot"></span>
          <span id="ollama-text">Checking Ollama…</span>
        </div>
        <div class="pill" title="Live GPU VRAM usage (auto-refreshes every 2.5s)">
          <span id="vram-text" class="mono">VRAM: …</span>
          <div class="vram-bar-mini"><div id="vram-bar" class="vram-bar-fill" style="width:0%"></div></div>
        </div>
        <button id="btn-theme" type="button" class="btn btn-sm">☀/☾</button>
      </div>
    </header>

    <div class="layout">
      <aside class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
          <span class="section-label" style="margin:0;">Folders</span>
          <button id="btn-refresh-folders" type="button" class="btn btn-sm">↻</button>
        </div>
        <div id="folder-list" class="folder-list"></div>
        <div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border);font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:6px;">
          <div style="display:flex;justify-content:space-between;"><span>Loaded in VRAM</span><span id="loaded-models" class="mono" style="color:var(--fg);">None</span></div>
          <div style="display:flex;justify-content:space-between;"><span>Auto Workers</span><span id="rec-workers" class="mono" style="color:var(--fg);">1</span></div>
          <div style="display:flex;justify-content:space-between;gap:8px;"><span>Sources</span><span id="active-sources-label" style="color:var(--fg);text-align:right;">DDG · Bing · OV · WM</span></div>
        </div>
      </aside>

      <main class="stack">
        <section class="card">
          <div class="grid-form">
            <div class="field">
              <label for="query-input">Subject / Query</label>
              <input id="query-input" type="text" placeholder="e.g. coffee mug, dildo, facial, portrait..." />
            </div>
            <div class="field">
              <label for="desc-input">Description <span class="mono">(-d, optional)</span></label>
              <input id="desc-input" type="text" placeholder="Clarify meaning, intensity, or traits..." />
            </div>
            <div class="field">
              <label for="count-input">Target <span class="mono">(-n)</span></label>
              <input id="count-input" type="number" min="1" max="500" value="20" class="mono" />
            </div>
          </div>

          <div class="controls-row">
            <div class="controls-group">
              <div class="field">
                <label>Mode</label>
                <div class="segmented">
                  <button type="button" class="seg-btn active" data-mode="auto">Auto</button>
                  <button type="button" class="seg-btn" data-mode="object">Object</button>
                  <button type="button" class="seg-btn" data-mode="scene">Scene</button>
                </div>
              </div>
              <div id="gender-wrap" class="field">
                <label for="gender-select">Gender <span class="mono">(-g · scenes)</span></label>
                <select id="gender-select">
                  <option value="female" selected>Female (default)</option>
                  <option value="male">Male</option>
                  <option value="trans-woman">Trans Woman</option>
                  <option value="trans-man">Trans Man</option>
                  <option value="any">Any</option>
                </select>
              </div>
              <label class="check-pill">
                <input id="nobg-check" type="checkbox" />
                <span>Plain / White BG</span>
              </label>
              <label class="check-pill" title="Enable NSFW real-photo sources: PornPics, RedGIFs, Erome, xHamster (+ DDG fallback)">
                <input id="nsfw-real-check" type="checkbox" />
                <span>NSFW Real</span>
              </label>
              <label class="check-pill" title="Enable NSFW illustrated/hentai/furry source: e621 (+ DDG fallback)">
                <input id="nsfw-art-check" type="checkbox" />
                <span>NSFW Art</span>
              </label>
            </div>

            <div class="controls-group">
              <button id="btn-advanced" type="button" class="btn">Advanced ▾</button>
              <button id="btn-clean" type="button" class="btn">Clean Existing</button>
              <button id="btn-run" type="button" class="btn btn-primary">▶ Start Search</button>
              <button id="btn-stop" type="button" class="btn btn-danger hidden">■ Stop &amp; Unload</button>
            </div>
          </div>

          <div id="advanced-drawer" class="drawer hidden">
            <div class="adv-grid">
              <div class="field">
                <label for="exclude-input">Exclude Lookalikes (--exclude)</label>
                <input id="exclude-input" type="text" placeholder="e.g. vibrators, buttons, cords" />
              </div>
              <div class="field">
                <label for="model-select">VL Model (--model)</label>
                <select id="model-select" class="mono">
                  <option value="huihui_ai/qwen3-vl-abliterated:8b-instruct">qwen3-vl-abliterated:8b-instruct (Default)</option>
                  <option value="huihui_ai/qwen3-vl-abliterated:4b-instruct">qwen3-vl-abliterated:4b-instruct (Faster)</option>
                </select>
              </div>
              <div class="field">
                <label for="workers-select">Parallel VLM Workers (-j)</label>
                <select id="workers-select">
                  <option value="auto" selected>Auto from free VRAM</option>
                  <option value="1">1</option>
                  <option value="2">2</option>
                  <option value="3">3</option>
                  <option value="4">4</option>
                </select>
              </div>
              <div class="field">
                <label for="score-range">Min Score: <span id="score-readout" class="mono">7/10</span></label>
                <input id="score-range" type="range" min="1" max="10" value="7" />
              </div>
              <div class="field">
                <label for="minsize-input">Min Size px (--min-size)</label>
                <input id="minsize-input" type="number" value="400" step="50" min="100" class="mono" />
              </div>
              <div class="field">
                <label for="safesearch-select">SafeSearch</label>
                <select id="safesearch-select">
                  <option value="off" selected>Off (default)</option>
                  <option value="moderate">Moderate</option>
                  <option value="on">On</option>
                </select>
              </div>
            </div>

            <div class="controls-group">
              <label class="check-pill"><input id="allow-multi-check" type="checkbox" /> Allow Multiple</label>
              <label class="check-pill"><input id="allow-people-check" type="checkbox" /> Allow People</label>
              <label class="check-pill"><input id="keep-loaded-check" type="checkbox" /> Keep Model Loaded</label>
              <label class="check-pill"><input id="report-check" type="checkbox" checked /> Save _report.json</label>
            </div>

            <div class="cli-box">
              <code id="cli-preview"></code>
              <button id="btn-copy-cli" type="button" class="btn btn-sm">Copy CLI</button>
            </div>
          </div>
        </section>

        <section class="card">
          <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;font-size:12px;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span id="run-dot" class="dot ok"></span>
              <span id="run-status" style="font-weight:600;">Idle</span>
              <span id="source-pill" class="pill hidden" style="padding:3px 8px;"></span>
            </div>
            <div style="display:flex;align-items:center;gap:12px;color:var(--muted);">
              <span id="stats-line" class="mono"></span>
              <button id="btn-toggle-log" type="button" class="btn btn-sm">Log</button>
            </div>
          </div>
          <div class="progress-track"><div id="progress-bar" class="progress-fill" style="width:0%"></div></div>
          <div id="spec-grid" class="spec-grid hidden">
            <div class="spec-box"><div class="k">Detected Mode</div><div id="spec-mode"></div></div>
            <div class="spec-box"><div class="k">Orientation</div><div id="spec-orient"></div></div>
            <div class="spec-box"><div class="k">Exclusions</div><div id="spec-excl"></div></div>
          </div>
          <div id="verbose-log" class="log-box hidden"></div>
        </section>

        <section class="stack">
          <div class="gallery-header">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <div class="segmented">
                <button id="tab-results" type="button" class="seg-btn active">Results <span id="gallery-count-pill" class="mono">0</span></button>
                <button id="tab-rejected" type="button" class="seg-btn">Rejected <span id="rejected-count-pill" class="mono">0</span></button>
              </div>
              <span id="starred-pill" class="pill mono hidden" style="padding:3px 8px;font-size:12px;color:var(--warning);">★ 0 great</span>
              <span id="banned-pill" class="pill mono hidden" style="padding:3px 8px;font-size:12px;color:var(--error);">0 banned</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <button id="btn-clear-bans" type="button" class="btn btn-sm hidden">Clear Ban List</button>
              <button id="btn-clear-folder" type="button" class="btn btn-danger btn-sm hidden">Clear Folder</button>
              <button id="btn-clear-rejected" type="button" class="btn btn-danger btn-sm hidden">Clear Rejected</button>
              <button id="btn-topup" type="button" class="btn btn-primary btn-sm hidden">+ Top Up Missing</button>
            </div>
          </div>
          <div id="gallery-grid" class="gallery-grid"></div>
        </section>
      </main>
    </div>
  </div>

  <div id="lightbox" class="modal-bg hidden">
    <div class="modal">
      <div class="modal-head">
        <div style="display:flex;align-items:center;gap:10px;min-width:0;">
          <span id="lb-title" class="mono" style="font-size:12px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
          <span id="lb-pos" class="pill mono" style="padding:2px 8px;font-size:11px;flex-shrink:0;"></span>
        </div>
        <button id="lb-close" type="button" class="btn btn-sm">✕ Close</button>
      </div>
      <div class="modal-body">
        <button id="lb-prev" type="button" class="lb-nav lb-prev" title="Previous image (←)" aria-label="Previous image">&#8249;</button>
        <img id="lb-img" alt="" />
        <button id="lb-next" type="button" class="lb-nav lb-next" title="Next image (→)" aria-label="Next image">&#8250;</button>
      </div>
      <div class="modal-foot">
        <div style="font-size:12px;">
          <div id="lb-meta" class="mono" style="color:var(--muted);"></div>
          <div id="lb-reason"></div>
        </div>
        <div style="display:flex;gap:8px;">
          <button id="lb-import" type="button" class="btn btn-primary btn-sm hidden" title="Import into results (I)">✓ Import</button>
          <button id="lb-star" type="button" class="btn btn-sm" title="Mark as great (F)">☆ Great</button>
          <button id="lb-delete" type="button" class="btn btn-sm" title="Delete without banning (D)">Delete (No Ban)</button>
          <button id="lb-ban" type="button" class="btn btn-danger btn-sm" title="Ban &amp; remove permanently (B)">⊘ Ban &amp; Remove</button>
        </div>
      </div>
      <div id="lb-hotkeys" class="lb-hotkeys">
        <span><kbd>←</kbd> <kbd>→</kbd> Navigate</span>
        <span id="lb-hk-fav"><kbd>F</kbd> Favorite</span>
        <span id="lb-hk-del"><kbd>D</kbd> Delete</span>
        <span id="lb-hk-ban"><kbd>B</kbd> Ban</span>
        <span id="lb-hk-imp" class="hidden"><kbd>I</kbd> Import</span>
        <span><kbd>Esc</kbd> Close</span>
      </div>
    </div>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);
    let currentFolder = null;
    let currentMode = 'auto';
    let currentTab = 'results';
    let currentImages = [];
    let currentRejected = [];
    let currentRejectedCount = 0;
    let currentBanned = 0;
    let currentStarred = 0;
    let isRunning = false;
    let lightboxFile = null;
    let lightboxIndex = -1;
    let removingImage = false;

    function slugify(s) {
      return (s || '').trim().toLowerCase().replace(/[^\w\s-]/g, '').replace(/[-\s]+/g, '_').replace(/^_+|_+$/g, '') || 'references';
    }

    function appendLog(msg) {
      const box = $('verbose-log');
      const line = document.createElement('div');
      line.textContent = msg;
      box.appendChild(line);
      box.scrollTop = box.scrollHeight;
    }

    function updateCLIPreview() {
      const q = $('query-input').value.trim() || 'subject';
      const d = $('desc-input').value.trim();
      const n = $('count-input').value || '20';
      const parts = ['.venv/bin/python ref_finder.py', JSON.stringify(q), `-n ${n}`];
      if (d) parts.push(`-d ${JSON.stringify(d)}`);
      if (currentMode === 'scene') parts.push('--scene');
      const g = $('gender-select').value;
      if (currentMode !== 'object' && g !== 'female') parts.push(`-g ${g}`);
      if ($('nobg-check').checked) parts.push('--no-bg');
      const excl = $('exclude-input').value.trim();
      if (excl) parts.push(`--exclude ${JSON.stringify(excl)}`);
      const mdl = $('model-select').value;
      if (mdl !== 'huihui_ai/qwen3-vl-abliterated:8b-instruct') parts.push(`--model ${mdl}`);
      const w = $('workers-select').value;
      if (w !== 'auto') parts.push(`-j ${w}`);
      if ($('score-range').value !== '7') parts.push(`--min-score ${$('score-range').value}`);
      if ($('minsize-input').value !== '400') parts.push(`--min-size ${$('minsize-input').value}`);
      if ($('safesearch-select').value !== 'off') parts.push(`--safesearch ${$('safesearch-select').value}`);
      if ($('allow-multi-check').checked) parts.push('--allow-multiple');
      if ($('allow-people-check').checked) parts.push('--allow-people');
      if ($('keep-loaded-check').checked) parts.push('--keep-loaded');
      if ($('report-check').checked) parts.push('--save-report');
      $('cli-preview').textContent = parts.join(' ');
      $('header-folder').textContent = `./images/${currentFolder || slugify(q)}/`;
    }

    function setMode(mode) {
      currentMode = mode;
      document.querySelectorAll('.seg-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
      const isObj = mode === 'object';
      $('gender-wrap').style.opacity = isObj ? '0.45' : '1';
      $('gender-select').disabled = isObj;
      updateCLIPreview();
    }

    function setRunningUI(running) {
      isRunning = running;
      $('btn-run').classList.toggle('hidden', running);
      $('btn-stop').classList.toggle('hidden', !running);
      $('btn-clean').disabled = running;
      $('run-dot').className = 'dot ' + (running ? 'run' : 'ok');
    }

    async function refreshStatus() {
      try {
        const res = await fetch('/api/status');
        if (!res.ok) return;
        const st = await res.json();
        setRunningUI(Boolean(st.running));
        $('rec-workers').textContent = String(st.recommended_workers || 1);

        if (st.ollama_running) {
          $('ollama-dot').className = 'dot ok';
          $('ollama-text').textContent = 'Ollama Online';
        } else {
          $('ollama-dot').className = 'dot warn';
          $('ollama-text').textContent = 'Ollama Idle (auto-starts)';
        }
        $('loaded-models').textContent = (st.loaded_models && st.loaded_models.length)
          ? st.loaded_models.map(m => m.split('/').pop()).join(', ')
          : 'Unloaded (0 VRAM)';

        if (st.vram) {
          const usedG = (st.vram.used_mb / 1024).toFixed(1);
          const totalG = (st.vram.total_mb / 1024).toFixed(1);
          const freeG = (st.vram.free_mb / 1024).toFixed(1);
          const pct = Math.min(100, Math.round((st.vram.used_mb / Math.max(1, st.vram.total_mb)) * 100));
          $('vram-text').textContent = `VRAM: ${usedG}/${totalG} GiB (${freeG} free)`;
          $('vram-bar').style.width = `${pct}%`;
        } else {
          $('vram-text').textContent = 'VRAM: N/A';
        }
      } catch (_) {}
    }

    async function refreshFolders(autoSelect = false) {
      try {
        const res = await fetch('/api/folders');
        if (!res.ok) return;
        const data = await res.json();
        const folders = data.folders || [];
        const list = $('folder-list');
        list.innerHTML = '';
        if (!folders.length) {
          list.innerHTML = '<div style="font-size:12px;color:var(--muted);">No folders yet. Start a search to create one.</div>';
          return;
        }
        if (autoSelect && !currentFolder) {
          currentFolder = folders[0].name;
          if (!$('query-input').value.trim()) $('query-input').value = currentFolder.replace(/_/g, ' ');
        }
        folders.forEach(f => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'folder-btn' + (f.name === currentFolder ? ' active' : '');
          const banBadge = f.banned_count > 0 ? `<span>⊘${f.banned_count}</span>` : '';
          const starBadge = f.starred_count > 0 ? `<span style="color:var(--warning);">★${f.starred_count}</span>` : '';
          btn.innerHTML = `<span class="mono" style="overflow:hidden;text-overflow:ellipsis;">${f.name}/</span><span class="folder-badges"><span>${f.image_count}</span>${starBadge}${banBadge}</span>`;
          btn.onclick = () => selectFolder(f.name);
          list.appendChild(btn);
        });
        if (autoSelect && currentFolder) await loadFolderImages(currentFolder);
      } catch (_) {}
    }

    async function selectFolder(name) {
      currentFolder = name;
      $('query-input').value = name.replace(/_/g, ' ');
      updateCLIPreview();
      await refreshFolders(false);
      await loadFolderImages(name);
      if (currentTab === 'rejected') {
        await loadRejectedImages(name);
      }
    }

    async function switchTab(tab) {
      currentTab = tab === 'rejected' ? 'rejected' : 'results';
      $('tab-results').classList.toggle('active', currentTab === 'results');
      $('tab-rejected').classList.toggle('active', currentTab === 'rejected');
      if (currentTab === 'rejected' && currentFolder) {
        await loadRejectedImages(currentFolder);
      } else {
        renderGallery();
      }
    }

    async function loadRejectedImages(name) {
      if (!name) return;
      try {
        const res = await fetch(`/api/folders/${encodeURIComponent(name)}/rejected`);
        if (!res.ok) return;
        const data = await res.json();
        currentRejected = data.images || [];
        currentRejectedCount = currentRejected.length;
        renderGallery();
      } catch (_) {}
    }

    async function loadFolderImages(name) {
      if (!name) return;
      try {
        const res = await fetch(`/api/folders/${encodeURIComponent(name)}/images`);
        if (!res.ok) return;
        const data = await res.json();
        currentImages = data.images || [];
        currentBanned = data.banned_count || 0;
        currentStarred = data.starred_count || 0;
        currentRejectedCount = data.rejected_count || 0;
        if (lightboxFile && currentTab === 'results') {
          const syncedIdx = currentImages.findIndex(x => x.file === lightboxFile);
          if (syncedIdx >= 0) {
            lightboxIndex = syncedIdx;
            updateLightboxNav();
          }
        }
        renderGallery();
      } catch (_) {}
    }

    function activeList() {
      return currentTab === 'rejected' ? currentRejected : currentImages;
    }

    function renderGallery() {
      const target = Math.max(1, parseInt($('count-input').value || '20', 10));
      const count = currentImages.length;
      const missing = Math.max(0, target - count);
      $('gallery-count-pill').textContent = `${count}/${target}`;
      $('rejected-count-pill').textContent = `${currentRejectedCount}`;
      $('progress-bar').style.width = `${Math.min(100, Math.round((count / target) * 100))}%`;

      if (currentStarred > 0) {
        $('starred-pill').textContent = `★ ${currentStarred} great`;
        $('starred-pill').classList.remove('hidden');
      } else {
        $('starred-pill').classList.add('hidden');
      }

      if (currentBanned > 0) {
        $('banned-pill').textContent = `⊘ ${currentBanned} banned`;
        $('banned-pill').classList.remove('hidden');
        $('btn-clear-bans').classList.remove('hidden');
      } else {
        $('banned-pill').classList.add('hidden');
        $('btn-clear-bans').classList.add('hidden');
      }

      $('btn-clear-folder').classList.toggle('hidden', !(currentTab === 'results' && count > 0 && currentFolder));
      $('btn-clear-rejected').classList.toggle('hidden', !(currentTab === 'rejected' && currentRejectedCount > 0 && currentFolder));

      if (missing > 0 && currentFolder && !isRunning) {
        $('btn-topup').textContent = `+ Top Up ${missing} Missing`;
        $('btn-topup').classList.remove('hidden');
      } else {
        $('btn-topup').classList.add('hidden');
      }

      const grid = $('gallery-grid');
      grid.innerHTML = '';

      if (currentTab === 'rejected') {
        if (!currentRejected.length) {
          grid.innerHTML = '<div class="card" style="grid-column:1/-1;color:var(--muted);font-size:13px;">No rejected images stored for this folder.</div>';
          return;
        }
        currentRejected.forEach(img => {
          const card = document.createElement('div');
          card.className = 'img-card';
          const dims = (img.width && img.height) ? `${img.width}x${img.height}` : '';
          const scoreLabel = img.score != null ? `${img.score}/10` : '';
          const flagLabel = img.flags ? `${img.flags}${scoreLabel ? ' · ' + scoreLabel : ''}` : scoreLabel;
          card.innerHTML = `
            <div class="img-wrap">
              <img src="${img.url}" loading="lazy" alt="${img.file}" />
              ${flagLabel ? `<span class="badge-tl" style="color:var(--error);">${flagLabel}</span>` : ''}
              <button type="button" class="ban-btn-card" style="background:rgba(34,197,94,0.88);border-color:rgba(34,197,94,0.95);" title="Import into results (I)">✓ Import</button>
            </div>
            <div class="img-meta">
              <div class="img-meta-top">
                <span style="overflow:hidden;text-overflow:ellipsis;">${img.file}</span>
                <span style="color:var(--muted);flex-shrink:0;">${dims}</span>
              </div>
              <div class="img-reason">${img.reason || '&nbsp;'}</div>
            </div>
          `;
          card.querySelector('.img-wrap').addEventListener('click', (e) => {
            if (e.target.closest('.ban-btn-card')) return;
            openLightbox(img);
          });
          card.querySelector('.ban-btn-card').addEventListener('click', (e) => {
            e.stopPropagation();
            importRejectedImage(img.file);
          });
          grid.appendChild(card);
        });
        return;
      }

      if (!currentImages.length) {
        grid.innerHTML = '<div class="card" style="grid-column:1/-1;color:var(--muted);font-size:13px;">No saved images in this folder yet.</div>';
        return;
      }
      currentImages.forEach(img => {
        const card = document.createElement('div');
        card.className = 'img-card' + (img.starred ? ' is-starred' : '');
        const dims = (img.width && img.height) ? `${img.width}x${img.height}` : '';
        const scoreLabel = img.score != null ? `${img.score}/10` : (img.index != null ? `#${img.index}` : '');
        card.innerHTML = `
          <div class="img-wrap">
            <img src="${img.url}" loading="lazy" alt="${img.file}" />
            ${scoreLabel ? `<span class="badge-tl">${scoreLabel}</span>` : ''}
            <button type="button" class="ban-btn-card" title="Ban & delete so this image is never processed again">⊘ Ban</button>
            <button type="button" class="star-btn-card ${img.starred ? 'is-starred' : ''}" title="Mark as great (F)">${img.starred ? '★' : '☆'}</button>
          </div>
          <div class="img-meta">
            <div class="img-meta-top">
              <span style="overflow:hidden;text-overflow:ellipsis;">${img.file}</span>
              <span style="color:var(--muted);flex-shrink:0;">${dims}</span>
            </div>
            <div class="img-reason">${img.reason || '&nbsp;'}</div>
          </div>
        `;
        card.querySelector('.img-wrap').addEventListener('click', (e) => {
          if (e.target.closest('.ban-btn-card') || e.target.closest('.star-btn-card')) return;
          openLightbox(img);
        });
        card.querySelector('.ban-btn-card').addEventListener('click', (e) => {
          e.stopPropagation();
          banImage(img.file);
        });
        card.querySelector('.star-btn-card').addEventListener('click', (e) => {
          e.stopPropagation();
          toggleFavorite(img.file);
        });
        grid.appendChild(card);
      });
    }

    function updateLightboxNav() {
      const list = activeList();
      const total = list.length;
      $('lb-pos').textContent = (lightboxIndex >= 0 && total > 0) ? `${lightboxIndex + 1} / ${total}` : '';
      const disabled = total <= 1;
      $('lb-prev').disabled = disabled;
      $('lb-next').disabled = disabled;
    }

    function openLightboxAt(index) {
      const list = activeList();
      if (!list.length) {
        closeLightbox();
        return;
      }
      const clamped = ((index % list.length) + list.length) % list.length;
      const img = list[clamped];
      lightboxIndex = clamped;
      lightboxFile = img.file;
      const isRej = currentTab === 'rejected';
      $('lb-title').textContent = isRej ? `${currentFolder}/_rejected/${img.file}` : `${currentFolder}/${img.file}`;
      $('lb-img').src = img.url;
      const dims = (img.width && img.height) ? `${img.width}x${img.height}` : '';
      const sc = img.score != null ? ` · score=${img.score}/10` : '';
      const ds = img.desc_score != null ? ` · desc=${img.desc_score}/10` : '';
      const fl = isRej && img.flags ? ` · ${img.flags}` : '';
      $('lb-meta').textContent = `${dims}${sc}${ds}${fl}`;
      $('lb-reason').textContent = img.reason || '';
      $('lb-import').classList.toggle('hidden', !isRej);
      $('lb-star').classList.toggle('hidden', isRej);
      $('lb-delete').classList.toggle('hidden', isRej);
      $('lb-ban').classList.toggle('hidden', isRej);
      $('lb-hk-fav').classList.toggle('hidden', isRej);
      $('lb-hk-del').classList.toggle('hidden', isRej);
      $('lb-hk-ban').classList.toggle('hidden', isRej);
      $('lb-hk-imp').classList.toggle('hidden', !isRej);
      if (!isRej) {
        const starBtn = $('lb-star');
        starBtn.textContent = img.starred ? '★ Great' : '☆ Great';
        starBtn.classList.toggle('is-starred', !!img.starred);
      }
      updateLightboxNav();
      $('lightbox').classList.remove('hidden');
    }

    function openLightbox(img) {
      const list = activeList();
      const idx = list.findIndex(x => x.file === img.file);
      openLightboxAt(idx >= 0 ? idx : 0);
    }

    function stepLightbox(delta) {
      const list = activeList();
      if (lightboxFile === null || list.length <= 1) return;
      const curIdx = list.findIndex(x => x.file === lightboxFile);
      const baseIdx = curIdx >= 0 ? curIdx : Math.max(0, lightboxIndex);
      openLightboxAt(baseIdx + delta);
    }

    function closeLightbox() {
      lightboxFile = null;
      lightboxIndex = -1;
      $('lightbox').classList.add('hidden');
    }

    async function removeImage(filename, action) {
      if (!currentFolder || removingImage) return;
      removingImage = true;
      try {
        const wasInLightbox = (lightboxFile === filename);
        const prevIdx = currentImages.findIndex(x => x.file === filename);
        const res = await fetch(`/api/folders/${encodeURIComponent(currentFolder)}/${action}`, {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({filename}),
        });
        if (!res.ok) return;
        await loadFolderImages(currentFolder);
        await refreshFolders(false);
        if (wasInLightbox) {
          if (!currentImages.length) {
            closeLightbox();
          } else {
            const nextIdx = Math.min(Math.max(0, prevIdx), currentImages.length - 1);
            openLightboxAt(nextIdx);
          }
        }
      } finally {
        removingImage = false;
      }
    }

    async function banImage(filename) {
      await removeImage(filename, 'ban');
    }

    async function deleteImage(filename) {
      await removeImage(filename, 'delete');
    }

    async function importRejectedImage(filename) {
      if (!currentFolder || !filename) return;
      const wasInLightbox = lightboxFile === filename && currentTab === 'rejected';
      const oldIdx = currentRejected.findIndex(x => x.file === filename);
      const res = await fetch(`/api/folders/${encodeURIComponent(currentFolder)}/rejected/import`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({filename}),
      });
      if (!res.ok) return;
      const data = await res.json();
      currentRejected = currentRejected.filter(x => x.file !== filename);
      currentRejectedCount = data.rejected_count ?? currentRejected.length;
      renderGallery();
      await loadFolderImages(currentFolder);
      await refreshFolders(false);
      if (wasInLightbox) {
        if (!currentRejected.length) {
          closeLightbox();
        } else {
          openLightboxAt(Math.min(Math.max(0, oldIdx), currentRejected.length - 1));
        }
      }
    }

    async function clearFolder() {
      if (!currentFolder) return;
      const count = currentImages.length;
      if (!window.confirm(`Clear all ${count} saved result image(s) in '${currentFolder}'? This cannot be undone.`)) {
        return;
      }
      const res = await fetch(`/api/folders/${encodeURIComponent(currentFolder)}/clear`, {method: 'POST'});
      if (!res.ok) return;
      closeLightbox();
      await loadFolderImages(currentFolder);
      await refreshFolders(false);
    }

    async function clearRejected() {
      if (!currentFolder) return;
      const count = currentRejectedCount;
      if (!window.confirm(`Clear all ${count} rejected image(s) in '${currentFolder}'?`)) {
        return;
      }
      const res = await fetch(`/api/folders/${encodeURIComponent(currentFolder)}/rejected/clear`, {method: 'POST'});
      if (!res.ok) return;
      closeLightbox();
      currentRejected = [];
      currentRejectedCount = 0;
      renderGallery();
      await refreshFolders(false);
    }

    async function toggleFavorite(filename) {
      if (!currentFolder) return;
      const res = await fetch(`/api/folders/${encodeURIComponent(currentFolder)}/favorite`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({filename}),
      });
      if (!res.ok) return;
      const data = await res.json();
      const target = currentImages.find(x => x.file === filename);
      if (target) target.starred = !!data.starred;
      currentStarred = data.starred_count || 0;
      renderGallery();
      await refreshFolders(false);
      if (lightboxFile === filename) {
        const starBtn = $('lb-star');
        starBtn.textContent = data.starred ? '★ Great' : '☆ Great';
        starBtn.classList.toggle('is-starred', !!data.starred);
      }
    }

    async function startRun(cleanExisting = false) {
      const query = $('query-input').value.trim();
      if (!query) { alert('Enter a subject/query first.'); return; }
      const payload = {
        query,
        description: $('desc-input').value.trim(),
        count: parseInt($('count-input').value || '20', 10),
        mode: currentMode,
        gender: $('gender-select').value,
        no_bg: $('nobg-check').checked,
        clean_existing: cleanExisting,
        exclude: $('exclude-input').value.trim(),
        model: $('model-select').value,
        workers: $('workers-select').value,
        min_score: parseInt($('score-range').value, 10),
        min_size: parseInt($('minsize-input').value || '400', 10),
        safesearch: $('safesearch-select').value,
        nsfw_real: $('nsfw-real-check').checked,
        nsfw_illustrated: $('nsfw-art-check').checked,
        allow_multiple: $('allow-multi-check').checked,
        allow_people: $('allow-people-check').checked,
        keep_loaded: $('keep-loaded-check').checked,
        save_report: $('report-check').checked,
      };
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        appendLog(`[ERROR] ${data.message || data.error}`);
        $('verbose-log').classList.remove('hidden');
        return;
      }
      currentFolder = data.folder;
      setRunningUI(true);
      $('run-status').textContent = `Running · ${data.folder}/`;
      await refreshFolders(false);
      await loadFolderImages(currentFolder);
    }

    function connectSSE() {
      const es = new EventSource('/api/events');
      es.onmessage = async (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'spec') {
            $('spec-grid').classList.remove('hidden');
            $('spec-mode').textContent = msg.mode || '';
            $('spec-orient').textContent = msg.orientation || '';
            $('spec-excl').textContent = msg.exclusions || 'None';
          } else if (msg.type === 'source' && msg.backend) {
            $('source-pill').textContent = `Source: ${msg.backend}`;
            $('source-pill').classList.remove('hidden');
          } else if (msg.type === 'stats') {
            $('stats-line').textContent = `Checked ${msg.inspected} · Skipped ${msg.skipped} · Rejected ${msg.rejected}`;
            if (msg.log) appendLog(msg.log);
          } else if (msg.type === 'saved') {
            $('stats-line').textContent = `Checked ${msg.inspected} · Skipped ${msg.skipped} · Rejected ${msg.rejected}`;
            appendLog(`Saved (${msg.total}/${msg.target}) ${msg.file} (${msg.reason})`);
            if (msg.folder === currentFolder) {
              await loadFolderImages(currentFolder);
            }
            await refreshFolders(false);
          } else if (msg.type === 'rejected_saved') {
            if (msg.folder === currentFolder) {
              currentRejectedCount += 1;
              if (currentTab === 'rejected') {
                currentRejected.unshift({
                  file: msg.file,
                  url: msg.url,
                  width: msg.width,
                  height: msg.height,
                  flags: msg.flags || '',
                  score: msg.score,
                  desc_score: msg.desc_score,
                  reason: msg.reason || '',
                });
              }
              renderGallery();
            }
          } else if (msg.type === 'log' && msg.message) {
            appendLog(msg.message);
          } else if (msg.type === 'error') {
            appendLog(`[ERROR] ${msg.message}`);
            $('verbose-log').classList.remove('hidden');
          } else if (msg.type === 'done') {
            $('run-status').textContent = msg.cancelled
              ? `Stopped · ${msg.total}/${msg.target} images`
              : `Done · ${msg.total}/${msg.target} images`;
            if (currentFolder) await loadFolderImages(currentFolder);
            await refreshFolders(false);
            await refreshStatus();
          } else if (msg.type === 'idle') {
            setRunningUI(false);
            await refreshStatus();
          }
        } catch (_) {}
      };
    }

    // Event wiring
    document.querySelectorAll('.seg-btn').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
    ['query-input', 'desc-input', 'count-input', 'gender-select', 'nobg-check', 'exclude-input',
     'model-select', 'workers-select', 'minsize-input', 'safesearch-select', 'allow-multi-check',
     'allow-people-check', 'keep-loaded-check', 'report-check'].forEach(id => {
      $(id).addEventListener('input', updateCLIPreview);
      $(id).addEventListener('change', updateCLIPreview);
    });
    $('score-range').addEventListener('input', () => {
      $('score-readout').textContent = `${$('score-range').value}/10`;
      updateCLIPreview();
    });
    $('btn-advanced').addEventListener('click', () => {
      const hidden = $('advanced-drawer').classList.toggle('hidden');
      $('btn-advanced').textContent = hidden ? 'Advanced ▾' : 'Advanced ▴';
    });
    $('btn-toggle-log').addEventListener('click', () => $('verbose-log').classList.toggle('hidden'));
    function updateSourcesLabel() {
      const realOn = $('nsfw-real-check').checked;
      const artOn = $('nsfw-art-check').checked;
      const parts = [];
      if (realOn) parts.push('PornPics', 'RedGIFs', 'Erome', 'xHamster');
      if (artOn) parts.push('e621');
      if (parts.length) {
        parts.push('DDG');
        $('active-sources-label').textContent = parts.join(' · ');
      } else {
        $('active-sources-label').textContent = 'DDG · Bing · OV · WM';
      }
    }

    $('nsfw-real-check').addEventListener('change', updateSourcesLabel);
    $('nsfw-art-check').addEventListener('change', updateSourcesLabel);

    $('btn-run').addEventListener('click', () => startRun(false));
    $('btn-topup').addEventListener('click', () => startRun(false));
    $('btn-clean').addEventListener('click', () => startRun(true));
    $('btn-stop').addEventListener('click', () => fetch('/api/stop', {method: 'POST'}));
    $('btn-refresh-folders').addEventListener('click', () => refreshFolders(false));
    $('btn-copy-cli').addEventListener('click', () => {
      navigator.clipboard?.writeText($('cli-preview').textContent).catch(() => {});
      $('btn-copy-cli').textContent = 'Copied!';
      setTimeout(() => ($('btn-copy-cli').textContent = 'Copy CLI'), 1200);
    });
    $('tab-results').addEventListener('click', () => switchTab('results'));
    $('tab-rejected').addEventListener('click', () => switchTab('rejected'));
    $('btn-clear-folder').addEventListener('click', clearFolder);
    $('btn-clear-rejected').addEventListener('click', clearRejected);
    $('btn-clear-bans').addEventListener('click', async () => {
      if (!currentFolder) return;
      await fetch(`/api/folders/${encodeURIComponent(currentFolder)}/clear-bans`, {method: 'POST'});
      await loadFolderImages(currentFolder);
      await refreshFolders(false);
    });
    $('btn-theme').addEventListener('click', () => document.documentElement.classList.toggle('light'));
    $('lb-close').addEventListener('click', closeLightbox);
    $('lb-prev').addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(-1); });
    $('lb-next').addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(1); });
    $('lightbox').addEventListener('click', (e) => { if (e.target.id === 'lightbox') closeLightbox(); });
    $('lb-import').addEventListener('click', () => { if (lightboxFile && currentTab === 'rejected') importRejectedImage(lightboxFile); });
    $('lb-star').addEventListener('click', () => { if (lightboxFile) toggleFavorite(lightboxFile); });
    $('lb-ban').addEventListener('click', () => { if (lightboxFile) banImage(lightboxFile); });
    $('lb-delete').addEventListener('click', () => { if (lightboxFile) deleteImage(lightboxFile); });
    document.addEventListener('keydown', (e) => {
      if (lightboxFile === null) return;
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepLightbox(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepLightbox(1);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        closeLightbox();
      } else if ((e.key === 'i' || e.key === 'I') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (currentTab === 'rejected') {
          e.preventDefault();
          importRejectedImage(lightboxFile);
        }
      } else if ((e.key === 'd' || e.key === 'D') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (currentTab === 'results') {
          e.preventDefault();
          deleteImage(lightboxFile);
        }
      } else if ((e.key === 'f' || e.key === 'F') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (currentTab === 'results') {
          e.preventDefault();
          toggleFavorite(lightboxFile);
        }
      } else if ((e.key === 'b' || e.key === 'B') && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (currentTab === 'results') {
          e.preventDefault();
          banImage(lightboxFile);
        }
      }
    });

    // Init + live 2.5s auto-refresh for VRAM & Ollama status
    updateCLIPreview();
    refreshStatus();
    refreshFolders(true);
    connectSSE();
    setInterval(refreshStatus, 2500);
  </script>
</body>
</html>
"""
