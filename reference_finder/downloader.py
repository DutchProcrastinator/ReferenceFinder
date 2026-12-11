"""Download, validate, deduplicate, and prepare candidate images."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re
import time
from typing import Iterable
from urllib.parse import urlparse
import warnings

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/png,image/jpeg,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

DEFAULT_DOWNLOAD_TIMEOUT = httpx.Timeout(connect=5.0, read=6.0, write=5.0, pool=5.0)


def _download_headers_for_url(url: str) -> dict[str, str]:
    """Return request headers tailored for booru CDNs that block generic browser referers."""
    headers = dict(DEFAULT_HEADERS)
    host = urlparse(url).netloc.lower()
    if "donmai.us" in host:
        headers["Referer"] = "https://danbooru.donmai.us/"
        headers["User-Agent"] = "ReferenceFinder/0.1 (local-reference-curator)"
    elif "e621.net" in host:
        headers["Referer"] = "https://e621.net/"
        headers["User-Agent"] = "ReferenceFinder/0.1 (local-reference-curator)"
    elif "yande.re" in host:
        headers["Referer"] = "https://yande.re/"
    return headers

FORMAT_TO_EXT = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "TIFF": ".tiff",
    "GIF": ".gif",
}


@dataclass(slots=True)
class DownloadedImage:
    """Validated image payload ready for VLM inspection and saving."""

    url: str
    raw_bytes: bytes
    extension: str
    width: int
    height: int
    sha256: str
    dhash: int
    preview_b64: str
    preview_mime: str


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    if hasattr(gray, "get_flattened_data"):
        pixels = list(gray.get_flattened_data())
    else:
        pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return the Hamming distance between two integer perceptual hashes."""
    return (a ^ b).bit_count()


def load_existing_hashes(folder: Path) -> tuple[set[str], list[int]]:
    """Scan existing images in ``folder`` to avoid saving duplicates on re-runs."""
    sha_set: set[str] = set()
    dhash_list: list[int] = []
    if not folder.exists():
        return sha_set, dhash_list

    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        try:
            data = path.read_bytes()
            sha_set.add(hashlib.sha256(data).hexdigest())
            with Image.open(BytesIO(data)) as img:
                dhash_list.append(compute_dhash(img))
        except Exception:
            continue
    return sha_set, dhash_list


def next_image_index(folder: Path) -> int:
    """Find the next 1-based numeric index for saved reference images."""
    if not folder.exists():
        return 1
    highest = 0
    for path in folder.iterdir():
        if not path.is_file():
            continue
        stem = path.stem.split("_", 1)[0]
        if stem.isdigit():
            highest = max(highest, int(stem))
    return highest + 1


def encode_preview(image: Image.Image, max_side: int = 768) -> tuple[str, str]:
    """Resize ``image`` in-memory and return ``(base64_str, mime_type)``."""
    img = ImageOps.exif_transpose(image)
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    buf = BytesIO()
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img.convert("RGBA").save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        img.convert("RGB").save(buf, format="JPEG", quality=88)
        mime = "image/jpeg"

    return base64.b64encode(buf.getvalue()).decode("ascii"), mime


_MONOCHROME_RE = re.compile(
    r"\b(?:black\s*(?:and|&|/|-)\s*white|b\s*[&/]\s*w|bw|grayscale|greyscale|"
    r"monochrome|monochromatic|sepia|line\s*art|lineart|pencil\s+drawing|"
    r"ink\s+drawing|charcoal|sketch)\b",
    re.IGNORECASE,
)


def wants_monochrome(query: str, description: str = "", custom_criteria: str = "") -> bool:
    """Return True when the user's prompt explicitly asks for black-and-white/monochrome images."""
    combined = f"{query} {description} {custom_criteria}".strip()
    return bool(combined and _MONOCHROME_RE.search(combined))


def is_grayscale_image(image: Image.Image) -> bool:
    """Return True if ``image`` is grayscale or effectively monochrome."""
    if image.mode in ("1", "L", "LA"):
        return True
    thumb = image.convert("RGB")
    thumb.thumbnail((128, 128), Image.Resampling.BILINEAR)
    if hasattr(thumb, "get_flattened_data"):
        pixels = list(thumb.get_flattened_data())
    else:
        pixels = list(thumb.getdata())
    if not pixels:
        return False
    total_chroma = 0
    colored_count = 0
    for r, g, b in pixels:
        chroma = max(r, g, b) - min(r, g, b)
        total_chroma += chroma
        if chroma >= 24:
            colored_count += 1
    n = len(pixels)
    mean_chroma = total_chroma / n
    colored_ratio = colored_count / n
    return mean_chroma < 8.0 and colored_ratio < 0.015


def validate_and_prepare_image(
    url: str,
    raw_bytes: bytes,
    *,
    min_size: int = 400,
    max_aspect: float = 4.0,
    allow_animated: bool = False,
    allow_grayscale: bool = False,
    preview_max_side: int = 768,
) -> tuple[DownloadedImage | None, str | None]:
    """Validate raw downloaded bytes and construct a ``DownloadedImage``.

    Returns ``(DownloadedImage, None)`` on success, or ``(None, reason)`` if skipped.
    """
    if not raw_bytes:
        return None, "empty response"

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*AVIF.*", category=UserWarning)
            with Image.open(BytesIO(raw_bytes)) as verify_img:
                verify_img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return None, "invalid or unsupported image"

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*AVIF.*", category=UserWarning)
            warnings.filterwarnings("ignore", message=".*Palette images with Transparency.*", category=UserWarning)
            with Image.open(BytesIO(raw_bytes)) as img:
                fmt = (img.format or "").upper()
                if fmt not in FORMAT_TO_EXT:
                    return None, f"unsupported format {fmt or 'unknown'}"

                if not allow_animated and getattr(img, "is_animated", False):
                    return None, "animated image"

                oriented = ImageOps.exif_transpose(img)
                width, height = oriented.size
                if min(width, height) < min_size:
                    return None, f"too small ({width}x{height} < {min_size}px)"

                aspect = max(width / max(height, 1), height / max(width, 1))
                if aspect > max_aspect:
                    return None, f"extreme aspect ratio ({aspect:.1f})"

                if not allow_grayscale and is_grayscale_image(oriented):
                    return None, "black and white / grayscale"

                sha256 = hashlib.sha256(raw_bytes).hexdigest()
                dhash = compute_dhash(oriented)
                preview_b64, preview_mime = encode_preview(oriented, max_side=preview_max_side)
    except Exception as exc:
        return None, f"image decode error: {exc}"

    return (
        DownloadedImage(
            url=url,
            raw_bytes=raw_bytes,
            extension=FORMAT_TO_EXT[fmt],
            width=width,
            height=height,
            sha256=sha256,
            dhash=dhash,
            preview_b64=preview_b64,
            preview_mime=preview_mime,
        ),
        None,
    )


def download_candidate(
    client: httpx.Client,
    url: str,
    *,
    min_size: int = 400,
    max_aspect: float = 4.0,
    max_bytes: int = 25 * 1024 * 1024,
    max_seconds: float = 10.0,
    allow_animated: bool = False,
    allow_grayscale: bool = False,
    seen_sha256: set[str] | None = None,
    seen_dhashes: Iterable[int] = (),
    dhash_threshold: int = 5,
) -> tuple[DownloadedImage | None, str | None]:
    """Download an image URL, validate dimensions/format, and check duplicates."""
    deadline = time.monotonic() + max_seconds
    try:
        with client.stream("GET", url, headers=_download_headers_for_url(url), follow_redirects=True) as resp:
            if resp.status_code >= 400:
                return None, f"HTTP {resp.status_code}"

            content_type = (resp.headers.get("content-type") or "").lower()
            if content_type and not (
                content_type.startswith("image/") or "octet-stream" in content_type
            ):
                return None, f"non-image content-type ({content_type.split(';')[0]})"

            content_length = resp.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                return None, "exceeds max file size"

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_bytes():
                if time.monotonic() > deadline:
                    return None, "download timed out"
                total += len(chunk)
                if total > max_bytes:
                    return None, "exceeds max file size"
                chunks.append(chunk)
            raw_bytes = b"".join(chunks)
    except httpx.HTTPError as exc:
        return None, f"download error ({type(exc).__name__})"

    prepared, err = validate_and_prepare_image(
        url,
        raw_bytes,
        min_size=min_size,
        max_aspect=max_aspect,
        allow_animated=allow_animated,
        allow_grayscale=allow_grayscale,
    )
    if prepared is None:
        return None, err

    if seen_sha256 is not None and prepared.sha256 in seen_sha256:
        return None, "exact duplicate"

    for prev_hash in seen_dhashes:
        if hamming_distance(prepared.dhash, prev_hash) <= dhash_threshold:
            return None, "near-duplicate image"

    return prepared, None
