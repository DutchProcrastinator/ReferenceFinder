"""Persistent per-folder image ban list (SHA-256 + perceptual dHash)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any, Sequence

from PIL import Image

from .downloader import compute_dhash, hamming_distance

BAN_FILENAME = "_banned.json"
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})


def ban_list_path(folder: Path) -> Path:
    """Return the path to ``_banned.json`` inside ``folder``."""
    return folder / BAN_FILENAME


def load_banned_entries(folder: Path) -> list[dict[str, Any]]:
    """Load raw banned-image records from ``folder/_banned.json``."""
    path = ban_list_path(folder)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, dict)]


def save_banned_entries(folder: Path, entries: list[dict[str, Any]]) -> None:
    """Persist ``entries`` atomically into ``folder/_banned.json``."""
    folder.mkdir(parents=True, exist_ok=True)
    path = ban_list_path(folder)
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def load_banned_hashes(folder: Path) -> tuple[set[str], list[int]]:
    """Return ``(banned_sha256_set, banned_dhash_list)`` for ``folder``."""
    sha_set: set[str] = set()
    dhashes: list[int] = []
    for entry in load_banned_entries(folder):
        sha = entry.get("sha256")
        if isinstance(sha, str) and sha:
            sha_set.add(sha)
        dh = entry.get("dhash")
        if isinstance(dh, int):
            dhashes.append(dh)
        elif isinstance(dh, str):
            try:
                dhashes.append(int(dh, 16) if dh.startswith("0x") else int(dh))
            except ValueError:
                pass
    return sha_set, dhashes


def is_banned_image(
    sha256: str,
    dhash: int,
    banned_sha256: set[str],
    banned_dhashes: Sequence[int],
    *,
    dhash_threshold: int = 5,
) -> bool:
    """Return True if ``sha256`` or ``dhash`` matches any banned image."""
    if sha256 in banned_sha256:
        return True
    return any(hamming_distance(dhash, prev) <= dhash_threshold for prev in banned_dhashes)


def ban_image_file(image_path: Path, folder: Path | None = None) -> dict[str, Any]:
    """Record ``image_path``'s SHA-256 and perceptual dHash in ``_banned.json`` and delete it."""
    target_dir = folder or image_path.parent
    data = image_path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()

    dhash: int | None = None
    try:
        with Image.open(BytesIO(data)) as img:
            dhash = compute_dhash(img)
    except Exception:
        dhash = None

    entries = load_banned_entries(target_dir)
    existing_shas = {str(e.get("sha256") or "") for e in entries}
    record: dict[str, Any] = {
        "sha256": sha256,
        "dhash": dhash,
        "file": image_path.name,
        "banned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if sha256 not in existing_shas:
        entries.append(record)
        save_banned_entries(target_dir, entries)

    image_path.unlink(missing_ok=True)
    return record


def parse_ban_indices(tokens: Sequence[str]) -> list[int]:
    """Parse flexible CLI index tokens like ``['12,', '15,', '17']`` or ``['12,15,17']``."""
    indices: list[int] = []
    seen: set[int] = set()
    for token in tokens:
        for part in re.split(r"[\s,]+", token.strip()):
            if not part:
                continue
            if not part.isdigit():
                raise ValueError(f"Invalid image number {part!r}; expected positive integers (e.g. 12, 15, 17).")
            num = int(part)
            if num <= 0:
                raise ValueError(f"Invalid image number {num}; image numbers start at 1.")
            if num not in seen:
                seen.add(num)
                indices.append(num)
    if not indices:
        raise ValueError("Provide at least one image number to ban (e.g. -ban 'facial' 12, 15, 17).")
    return indices


def extract_image_index(path: Path) -> int | None:
    """Extract the leading numeric index from a saved image filename like ``012_abcd1234.jpg``."""
    stem = path.stem.split("_", 1)[0]
    if stem.isdigit():
        return int(stem)
    return None


def ban_indices_in_folder(
    folder: Path,
    indices: Sequence[int],
) -> tuple[list[str], list[int]]:
    """Ban and delete saved images matching ``indices`` inside ``folder``.

    Returns ``(banned_filenames, missing_indices)``.
    """
    if not folder.is_dir():
        return [], list(indices)

    by_index: dict[int, list[Path]] = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        idx = extract_image_index(path)
        if idx is not None:
            by_index.setdefault(idx, []).append(path)

    banned_files: list[str] = []
    missing: list[int] = []
    for idx in indices:
        matches = by_index.get(idx)
        if not matches:
            missing.append(idx)
            continue
        for match in matches:
            ban_image_file(match, folder=folder)
            banned_files.append(match.name)
    return banned_files, missing


def clear_ban_list(folder: Path) -> int:
    """Clear all entries in ``folder/_banned.json`` and return how many were removed."""
    entries = load_banned_entries(folder)
    count = len(entries)
    ban_list_path(folder).unlink(missing_ok=True)
    return count
