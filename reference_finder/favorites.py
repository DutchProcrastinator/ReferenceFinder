"""Persistent per-folder starred ('great') reference image store."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

FAVORITES_FILENAME = "_favorites.json"


def favorites_path(folder: Path) -> Path:
    """Return the path to ``_favorites.json`` inside ``folder``."""
    return folder / FAVORITES_FILENAME


def load_favorite_entries(folder: Path) -> list[dict[str, Any]]:
    """Load raw starred-image records from ``folder/_favorites.json``."""
    path = favorites_path(folder)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, dict) and isinstance(entry.get("file"), str)]


def save_favorite_entries(folder: Path, entries: list[dict[str, Any]]) -> None:
    """Persist ``entries`` into ``folder/_favorites.json``."""
    folder.mkdir(parents=True, exist_ok=True)
    favorites_path(folder).write_text(json.dumps(entries, indent=2), encoding="utf-8")


def load_favorite_filenames(folder: Path) -> set[str]:
    """Return filenames from ``_favorites.json`` that still exist in ``folder``."""
    result: set[str] = set()
    for entry in load_favorite_entries(folder):
        name = str(entry.get("file") or "").strip()
        if name and (folder / name).is_file():
            result.add(name)
    return result


def toggle_favorite(
    folder: Path,
    filename: str,
    *,
    meta: dict[str, Any] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Toggle ``filename`` in ``folder/_favorites.json``.

    Returns ``(is_starred, updated_entries)``.
    """
    entries = load_favorite_entries(folder)
    remaining = [e for e in entries if e.get("file") != filename]
    if len(remaining) != len(entries):
        save_favorite_entries(folder, remaining)
        return False, remaining

    record: dict[str, Any] = {
        "file": filename,
        "starred_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if meta:
        for key in ("reason", "depicted_item", "source_query"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                record[key] = val.strip()
    entries.append(record)
    save_favorite_entries(folder, entries)
    return True, entries


def remove_favorite(folder: Path, filename: str) -> bool:
    """Remove ``filename`` from ``folder/_favorites.json`` if present."""
    entries = load_favorite_entries(folder)
    remaining = [e for e in entries if e.get("file") != filename]
    if len(remaining) == len(entries):
        return False
    save_favorite_entries(folder, remaining)
    return True


def _load_report_index(folder: Path) -> dict[str, dict[str, Any]]:
    """Load ``_report.json`` entries keyed by filename if available."""
    report_path = folder / "_report.json"
    if not report_path.is_file():
        return {}
    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, list):
        return {}
    index: dict[str, dict[str, Any]] = {}
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("file"), str):
            index[item["file"]] = item
    return index


def build_favorite_focus_hints(folder: Path, *, max_examples: int = 5) -> str:
    """Summarize starred 'great' images in ``folder`` to guide future searches and judging."""
    entries = [
        e for e in load_favorite_entries(folder)
        if isinstance(e.get("file"), str) and (folder / e["file"]).is_file()
    ]
    if not entries:
        return ""

    report_index = _load_report_index(folder)
    lines: list[str] = []
    for entry in entries[:max_examples]:
        fname = str(entry["file"])
        rep = report_index.get(fname, {})
        reason = str(entry.get("reason") or rep.get("reason") or "").strip()
        depicted = str(entry.get("depicted_item") or rep.get("depicted_item") or "").strip()
        src_query = str(entry.get("source_query") or rep.get("source_query") or "").strip()

        parts: list[str] = []
        if depicted:
            parts.append(f"subject={depicted}")
        if reason:
            parts.append(f"traits={reason}")
        if src_query:
            parts.append(f"query={src_query!r}")
        if parts:
            lines.append(f"- {fname}: " + "; ".join(parts))

    if not lines:
        return (
            f"The user starred {len(entries)} existing reference image(s) as 'great' in this folder. "
            "Favor crisp, well-framed, high-clarity references matching this collection."
        )
    return "\n".join(lines)
