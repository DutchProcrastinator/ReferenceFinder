"""Multi-source image search with breadth-first pagination and adaptive source switchover."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import json
import re
from typing import Any, Iterator
from urllib.parse import quote

import httpx


DEFAULT_BACKENDS: tuple[str, ...] = ("duckduckgo", "bing", "openverse", "wikimedia")
NSFW_REAL_BACKENDS: tuple[str, ...] = ("pornpics", "redgifs", "erome", "xhamster")
NSFW_ILLUSTRATED_BACKENDS: tuple[str, ...] = ("danbooru", "e621", "yandere")
DDGS_BACKENDS: frozenset[str] = frozenset({"duckduckgo", "bing"})
API_USER_AGENT = "ReferenceFinder/0.1 (local visual reference CLI)"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0"
)


def resolve_backends(
    *,
    nsfw_real: bool = False,
    nsfw_illustrated: bool = False,
) -> tuple[str, ...]:
    """Return the ordered search backend list for the requested source mode."""
    if not nsfw_real and not nsfw_illustrated:
        return DEFAULT_BACKENDS
    ordered: list[str] = []
    if nsfw_real:
        ordered.extend(NSFW_REAL_BACKENDS)
    if nsfw_illustrated:
        ordered.extend(NSFW_ILLUSTRATED_BACKENDS)
    ordered.append("duckduckgo")
    return tuple(ordered)


@dataclass(slots=True)
class ImageCandidate:
    """Represents one candidate image returned by a search engine."""

    url: str
    title: str = ""
    source: str = ""
    width: int | None = None
    height: int | None = None
    thumbnail: str = ""
    search_query: str = ""
    backend: str = ""


class SearchBackendError(RuntimeError):
    """Raised when the search backend cannot be imported or all search attempts fail."""


def _patch_ddgs_duckduckgo_headers() -> None:
    """Strip HTTP/2-illegal ``Connection`` header from ddgs's DuckduckgoImages engine.

    ``ddgs 9.16.x`` includes ``Connection: keep-alive`` in ``DuckduckgoImages.headers_update``,
    which causes ``primp`` (HTTP/2) to abort every DuckDuckGo image query with
    ``user error: malformed headers``.
    """
    try:
        from ddgs.engines.duckduckgo_images import DuckduckgoImages  # type: ignore[import-not-found]
    except Exception:
        return
    headers = getattr(DuckduckgoImages, "headers_update", None)
    if isinstance(headers, Mapping) and any(k.lower() == "connection" for k in headers):
        DuckduckgoImages.headers_update = {
            k: v for k, v in headers.items() if k.lower() != "connection"
        }


def _import_ddgs() -> type[Any]:
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]

        _patch_ddgs_duckduckgo_headers()
        return DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore[import-not-found]

            return DDGS
        except ImportError as exc:
            raise SearchBackendError(
                "Missing 'ddgs' package. Install dependencies with: pip install -r requirements.txt"
            ) from exc


def _accepts_kwarg(params: Mapping[str, inspect.Parameter], name: str) -> bool:
    """Return True if ``params`` accepts ``name`` directly or via ``**kwargs``."""
    return name in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _call_images_api(
    client: Any,
    params: Mapping[str, inspect.Parameter],
    *,
    current_query: str,
    region: str,
    safesearch: str,
    max_results: int | None,
    page: int | None = None,
    backend: str | None = None,
) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {}
    if "query" in params:
        kwargs["query"] = current_query
    elif "keywords" in params:
        kwargs["keywords"] = current_query

    if _accepts_kwarg(params, "region"):
        kwargs["region"] = region
    if _accepts_kwarg(params, "safesearch"):
        kwargs["safesearch"] = safesearch
    if max_results is not None and _accepts_kwarg(params, "max_results"):
        kwargs["max_results"] = max_results
    if page is not None and _accepts_kwarg(params, "page"):
        kwargs["page"] = page
    if backend is not None and _accepts_kwarg(params, "backend"):
        kwargs["backend"] = backend

    if "query" in kwargs or "keywords" in kwargs:
        raw_results = client.images(**kwargs)
    else:
        raw_results = client.images(current_query, **kwargs)
    return list(raw_results or [])


def _search_openverse(
    http: httpx.Client,
    query: str,
    *,
    safesearch: str,
    page: int,
    page_size: int = 20,
) -> list[dict[str, Any]]:
    """Query the public Openverse image API (no API key required)."""
    params: dict[str, str] = {
        "q": query,
        "page": str(page),
        "page_size": str(min(20, max(1, page_size))),
        "mature": "true" if safesearch.lower() == "off" else "false",
    }
    resp = http.get(
        "https://api.openverse.org/v1/images/",
        params=params,
        headers={"User-Agent": API_USER_AGENT},
        timeout=8.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    items = payload.get("results") or []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = (item.get("url") or "").strip()
        if not url:
            continue
        out.append(
            {
                "image": url,
                "title": str(item.get("title") or ""),
                "url": str(item.get("foreign_landing_url") or ""),
                "width": item.get("width"),
                "height": item.get("height"),
                "thumbnail": str(item.get("thumbnail") or ""),
            }
        )
    return out


def _search_wikimedia(
    http: httpx.Client,
    query: str,
    *,
    page: int,
    page_size: int = 25,
) -> list[dict[str, Any]]:
    """Query Wikimedia Commons MediaWiki API for clean real-world reference photos."""
    limit = min(50, max(1, page_size))
    offset = (page - 1) * limit
    resp = http.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": str(limit),
            "gsroffset": str(offset),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "format": "json",
        },
        headers={"User-Agent": API_USER_AGENT},
        timeout=8.0,
    )
    resp.raise_for_status()
    pages = (resp.json().get("query") or {}).get("pages") or {}
    out: list[dict[str, Any]] = []
    for page_obj in pages.values():
        if not isinstance(page_obj, dict):
            continue
        infos = page_obj.get("imageinfo") or []
        if not infos or not isinstance(infos[0], dict):
            continue
        info = infos[0]
        mime = str(info.get("mime") or "").lower()
        if not mime.startswith("image/") or "svg" in mime:
            continue
        url = str(info.get("url") or "").strip()
        if not url:
            continue
        out.append(
            {
                "image": url,
                "title": str(page_obj.get("title") or ""),
                "url": str(info.get("descriptionurl") or ""),
                "width": info.get("width"),
                "height": info.get("height"),
                "thumbnail": "",
            }
        )
    return out


_PORNPICS_SIZE_RE = re.compile(r"/(?:300|460)/")
_EROME_ALBUM_RE = re.compile(r'href="(https://www\.erome\.com/a/[A-Za-z0-9]+)"')
_EROME_IMG_TAG_RE = re.compile(r'<img\b[^>]*class="[^"]*\bimg-front\b[^"]*"[^>]*>', re.IGNORECASE)
_HTML_ATTR_RE = re.compile(r'([a-zA-Z0-9_-]+)\s*=\s*"([^"]*)"')
_XHAMSTER_INITIALS_RE = re.compile(r"window\.initials\s*=\s*(\{.*?\});\s*</script>", re.DOTALL)
_IMAGE_URL_EXT_RE = re.compile(r"\.(?:jpe?g|png|webp)(?:\?|$)", re.IGNORECASE)


def _search_pornpics(
    http: httpx.Client,
    query: str,
    *,
    page: int,
    page_size: int = 20,
) -> list[dict[str, Any]]:
    """Query PornPics JSON search and upgrade gallery thumbnails to direct 1280px JPEGs."""
    limit = min(40, max(1, page_size))
    offset = (page - 1) * limit
    resp = http.get(
        "https://www.pornpics.com/search/srch.php",
        params={"q": query, "limit": str(limit), "offset": str(offset)},
        headers={"User-Agent": BROWSER_USER_AGENT},
        timeout=8.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        return []
    out: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        thumb = str(item.get("t_url_460") or item.get("t_url") or "").strip()
        if not thumb:
            continue
        full_url = _PORNPICS_SIZE_RE.sub("/1280/", thumb, count=1)
        out.append(
            {
                "image": full_url,
                "title": str(item.get("desc") or ""),
                "url": str(item.get("g_url") or ""),
                "width": None,
                "height": None,
                "thumbnail": str(item.get("t_url") or thumb),
            }
        )
    return out


def _get_redgifs_token(http: httpx.Client, token_cache: dict[str, str], *, force: bool = False) -> str:
    if not force and token_cache.get("token"):
        return token_cache["token"]
    resp = http.get(
        "https://api.redgifs.com/v2/auth/temporary",
        headers={"User-Agent": BROWSER_USER_AGENT},
        timeout=8.0,
    )
    resp.raise_for_status()
    token = str((resp.json() or {}).get("token") or "").strip()
    if not token:
        raise RuntimeError("RedGIFs temporary auth endpoint returned no token.")
    token_cache["token"] = token
    return token


def _search_redgifs(
    http: httpx.Client,
    query: str,
    *,
    page: int,
    page_size: int = 40,
    token_cache: dict[str, str],
) -> list[dict[str, Any]]:
    """Query RedGIFs v2 image search (``type=i``) using a free temporary Bearer token."""
    count = min(80, max(1, page_size))
    token = _get_redgifs_token(http, token_cache)
    params = {
        "search_text": query,
        "type": "i",
        "count": str(count),
        "page": str(page),
    }
    resp = http.get(
        "https://api.redgifs.com/v2/gifs/search",
        params=params,
        headers={
            "User-Agent": BROWSER_USER_AGENT,
            "Authorization": f"Bearer {token}",
        },
        timeout=8.0,
    )
    if resp.status_code == 401:
        token = _get_redgifs_token(http, token_cache, force=True)
        resp = http.get(
            "https://api.redgifs.com/v2/gifs/search",
            params=params,
            headers={
                "User-Agent": BROWSER_USER_AGENT,
                "Authorization": f"Bearer {token}",
            },
            timeout=8.0,
        )
    resp.raise_for_status()
    payload = resp.json()
    gifs = payload.get("gifs") if isinstance(payload, dict) else None
    if not isinstance(gifs, list):
        return []
    out: list[dict[str, Any]] = []
    for item in gifs:
        if not isinstance(item, dict):
            continue
        urls = item.get("urls") or {}
        if not isinstance(urls, dict):
            continue
        image_url = str(urls.get("hd") or urls.get("sd") or urls.get("poster") or "").strip()
        if not image_url or not _IMAGE_URL_EXT_RE.search(image_url):
            continue
        tags = item.get("tags") or []
        title = " ".join(str(t) for t in tags if t) if isinstance(tags, list) else str(item.get("id") or "")
        out.append(
            {
                "image": image_url,
                "title": title,
                "url": str(urls.get("html") or ""),
                "width": item.get("width"),
                "height": item.get("height"),
                "thumbnail": str(urls.get("thumbnail") or ""),
            }
        )
    return out


def _search_erome(
    http: httpx.Client,
    query: str,
    *,
    page: int,
    max_albums: int = 6,
) -> list[dict[str, Any]]:
    """Search Erome albums and parse direct ``img-front`` image URLs from top albums."""
    resp = http.get(
        "https://www.erome.com/search",
        params={"q": query, "page": str(page)},
        headers={"User-Agent": BROWSER_USER_AGENT},
        timeout=8.0,
    )
    resp.raise_for_status()
    album_urls = list(dict.fromkeys(_EROME_ALBUM_RE.findall(resp.text)))
    if not album_urls:
        return []

    out: list[dict[str, Any]] = []
    for album_url in album_urls[: max(1, max_albums)]:
        try:
            album_resp = http.get(
                album_url,
                headers={"User-Agent": BROWSER_USER_AGENT, "Referer": "https://www.erome.com/"},
                timeout=8.0,
            )
            album_resp.raise_for_status()
        except Exception:
            continue
        for tag_html in _EROME_IMG_TAG_RE.findall(album_resp.text):
            attrs = {k.lower(): v for k, v in _HTML_ATTR_RE.findall(tag_html)}
            image_url = (attrs.get("data-src") or attrs.get("src") or "").strip()
            if not image_url or not image_url.startswith("http"):
                continue
            if not _IMAGE_URL_EXT_RE.search(image_url):
                continue
            out.append(
                {
                    "image": image_url,
                    "title": attrs.get("alt", ""),
                    "url": album_url,
                    "width": attrs.get("width"),
                    "height": attrs.get("height"),
                    "thumbnail": "",
                }
            )
    return out


def _search_xhamster(
    http: httpx.Client,
    query: str,
    *,
    page: int,
) -> list[dict[str, Any]]:
    """Parse xHamster search page ``window.initials`` for high-resolution image thumbnails."""
    encoded_q = quote(query.strip(), safe="")
    if not encoded_q:
        return []
    resp = http.get(
        f"https://xhamster.com/search/{encoded_q}",
        params={"type": "photos", "page": str(page)},
        headers={"User-Agent": BROWSER_USER_AGENT},
        timeout=8.0,
    )
    resp.raise_for_status()
    match = _XHAMSTER_INITIALS_RE.search(resp.text)
    if not match:
        return []
    try:
        initials = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    search_result = initials.get("searchResult") if isinstance(initials, dict) else None
    if not isinstance(search_result, dict):
        return []

    items: list[dict[str, Any]] = []
    for key in ("photoThumbProps", "galleryThumbProps", "videoThumbProps"):
        candidate_list = search_result.get(key)
        if isinstance(candidate_list, list):
            items.extend(x for x in candidate_list if isinstance(x, dict))

    out: list[dict[str, Any]] = []
    for item in items:
        image_url = str(
            item.get("imageURL") or item.get("thumbBig") or item.get("thumbURL") or ""
        ).strip()
        if not image_url or not image_url.startswith("http"):
            continue
        out.append(
            {
                "image": image_url,
                "title": str(item.get("title") or ""),
                "url": str(item.get("pageURL") or ""),
                "width": None,
                "height": None,
                "thumbnail": str(item.get("thumbURL") or ""),
            }
        )
    return out


_E621_TAG_SYNONYMS: dict[str, str] = {
    "furry": "anthro",
    "furries": "anthro",
    "woman": "female",
    "women": "female",
    "girl": "female",
    "girls": "female",
    "man": "male",
    "men": "male",
    "boy": "male",
    "boys": "male",
    "trans-woman": "gynomorph",
    "trans-female": "gynomorph",
    "trans-man": "andromorph",
    "trans-male": "andromorph",
}

_E621_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "photo",
        "photograph",
        "rule34",
        "r34",
        "hentai",
        "porn",
        "fanart",
        "real",
        "realistic",
        "hd",
        "high",
        "resolution",
        "art",
        "artwork",
        "illustration",
        "drawing",
        "picture",
        "image",
        "pic",
        "portrait",
        "character",
        "person",
        "people",
        "scene",
        "shot",
        "studio",
        "isolated",
        "white",
        "background",
        "nsfw",
        "hentai",
        "cartoon",
        "digital",
        "painting",
        "reference",
        "single",
    }
)


def _normalize_booru_tags(
    query: str,
    *,
    synonyms: Mapping[str, str],
    max_tags: int,
) -> list[str]:
    """Map natural-language query terms to canonical booru tags."""
    raw_tokens = [w for w in re.sub(r"[^\w\s-]", " ", query.lower()).split() if w]
    tags: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        if token in _E621_FILLER_WORDS:
            continue
        mapped = synonyms.get(token)
        if mapped is None:
            mapped = token.replace("-", "_") if "-" in token else token
        if mapped in _E621_FILLER_WORDS or mapped in seen:
            continue
        seen.add(mapped)
        tags.append(mapped)
        if len(tags) >= max_tags:
            break
    return tags


def _normalize_e621_tags(query: str) -> list[str]:
    """Map natural-language query terms to canonical e621 booru tags (max 4)."""
    return _normalize_booru_tags(query, synonyms=_E621_TAG_SYNONYMS, max_tags=4)


def _fetch_e621_posts(
    http: httpx.Client,
    tags: str,
    *,
    limit: int,
    page: int,
) -> list[Any]:
    resp = http.get(
        "https://e621.net/posts.json",
        params={"tags": tags, "limit": str(limit), "page": str(page)},
        headers={"User-Agent": API_USER_AGENT},
        timeout=8.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, dict):
        posts = payload.get("posts") or []
    elif isinstance(payload, list):
        posts = payload
    else:
        return []
    return posts if isinstance(posts, list) else []


_GENERIC_BOORU_MODIFIERS: frozenset[str] = frozenset(
    {
        "female",
        "male",
        "1girl",
        "1boy",
        "solo",
        "anthro",
        "furry",
        "intersex",
        "ambiguous_gender",
    }
)


def _booru_tag_attempts(tag_list: list[str], *, max_tags: int) -> list[list[str]]:
    """Build ordered booru tag fallback attempts, trying `<name>_(<series>)` first when applicable."""
    attempts: list[list[str]] = []

    def _add(tags: list[str]) -> None:
        if tags and tags not in attempts:
            attempts.append(tags)

    if (
        len(tag_list) >= 2
        and tag_list[0] not in _GENERIC_BOORU_MODIFIERS
        and tag_list[1] not in _GENERIC_BOORU_MODIFIERS
    ):
        qualified = f"{tag_list[0]}_({tag_list[1]})"
        if len(tag_list) >= 3 and max_tags >= 2:
            _add([qualified, tag_list[2]])
        _add([qualified])

    _add(tag_list[:max_tags])
    if len(tag_list) > 2 and max_tags >= 2:
        _add(tag_list[:2])
    if len(tag_list) > 1:
        _add(tag_list[:1])
    return attempts


def _wants_comic(query: str) -> bool:
    q = query.lower()
    return "comic" in q or "manga" in q


def _is_comic_post(post: dict[str, Any]) -> bool:
    tags = post.get("tags")
    if isinstance(tags, dict):
        # e621 v2: {"general": [...], "meta": [...], ...}
        for group in tags.values():
            if isinstance(group, list) and any(t in {"comic", "4koma"} for t in group):
                return True
    elif isinstance(tags, str):
        # yande.re: space-separated string
        if any(t in {"comic", "4koma"} for t in tags.split()):
            return True
    tag_string = post.get("tag_string")
    if isinstance(tag_string, str) and any(t in {"comic", "4koma"} for t in tag_string.split()):
        return True
    return False


def _search_e621(
    http: httpx.Client,
    query: str,
    *,
    page: int,
    page_size: int = 40,
) -> list[dict[str, Any]]:
    """Query e621 public JSON posts API for illustrated/hentai/furry references."""
    tag_list = _normalize_e621_tags(query)
    if not tag_list:
        return []
    limit = min(75, max(1, page_size))

    attempts = _booru_tag_attempts(tag_list, max_tags=4)

    posts: list[Any] = []
    exclude_comic = not _wants_comic(query)
    for attempt_tags in attempts:
        query_tags = [*attempt_tags, "-comic"] if exclude_comic else attempt_tags
        posts = _fetch_e621_posts(http, " ".join(query_tags), limit=limit, page=page)
        if posts:
            break
    if not posts:
        return []

    out: list[dict[str, Any]] = []
    skip_exts = {"webm", "mp4", "gif", "swf"}
    for post in posts:
        if not isinstance(post, dict):
            continue
        if exclude_comic and _is_comic_post(post):
            continue
        post_id = post.get("id")
        image_url = ""
        thumb_url = ""
        width: Any = None
        height: Any = None
        ext = ""

        files_obj = post.get("files")
        file_obj = post.get("file")
        if isinstance(files_obj, dict):
            meta = files_obj.get("meta") if isinstance(files_obj.get("meta"), dict) else {}
            ext = str(meta.get("ext") or "").lower()
            if ext in skip_exts:
                continue
            orig = files_obj.get("original") if isinstance(files_obj.get("original"), dict) else {}
            sample = files_obj.get("sample") if isinstance(files_obj.get("sample"), dict) else {}
            preview = files_obj.get("preview") if isinstance(files_obj.get("preview"), dict) else {}
            size_bytes = _safe_int(meta.get("size")) or 0
            if size_bytes > 15_000_000 and sample.get("jpg"):
                image_url = str(sample.get("jpg") or "").strip()
                width, height = sample.get("width"), sample.get("height")
            else:
                image_url = str(orig.get("url") or sample.get("jpg") or "").strip()
                width, height = orig.get("width") or sample.get("width"), orig.get("height") or sample.get("height")
            thumb_url = str(preview.get("jpg") or "").strip()
        elif isinstance(file_obj, dict):
            ext = str(file_obj.get("ext") or "").lower()
            if ext in skip_exts:
                continue
            sample_obj = post.get("sample") if isinstance(post.get("sample"), dict) else {}
            preview_obj = post.get("preview") if isinstance(post.get("preview"), dict) else {}
            size_bytes = _safe_int(file_obj.get("size")) or 0
            if size_bytes > 15_000_000 and sample_obj.get("url"):
                image_url = str(sample_obj.get("url") or "").strip()
                width, height = sample_obj.get("width"), sample_obj.get("height")
            else:
                image_url = str(file_obj.get("url") or sample_obj.get("url") or "").strip()
                width, height = file_obj.get("width"), file_obj.get("height")
            thumb_url = str(preview_obj.get("url") or "").strip()

        if not image_url:
            continue
        out.append(
            {
                "image": image_url,
                "title": f"e621 #{post_id}" if post_id is not None else "e621",
                "url": f"https://e621.net/posts/{post_id}" if post_id is not None else "",
                "width": width,
                "height": height,
                "thumbnail": thumb_url,
            }
        )
    return out


_DANBOORU_TAG_SYNONYMS: dict[str, str] = {
    "woman": "1girl",
    "women": "1girl",
    "girl": "1girl",
    "girls": "1girl",
    "female": "1girl",
    "man": "1boy",
    "men": "1boy",
    "boy": "1boy",
    "boys": "1boy",
    "male": "1boy",
}


def _search_danbooru(
    http: httpx.Client,
    query: str,
    *,
    page: int,
    page_size: int = 40,
) -> list[dict[str, Any]]:
    """Query Danbooru public JSON posts API (max 2 tags for anonymous requests)."""
    tag_list = _normalize_booru_tags(query, synonyms=_DANBOORU_TAG_SYNONYMS, max_tags=2)
    if not tag_list:
        return []
    limit = min(100, max(1, page_size))

    attempts = _booru_tag_attempts(tag_list, max_tags=2)

    posts: list[Any] = []
    for attempt_tags in attempts:
        resp = http.get(
            "https://danbooru.donmai.us/posts.json",
            params={"tags": " ".join(attempt_tags), "limit": str(limit), "page": str(page)},
            headers={"User-Agent": API_USER_AGENT},
            timeout=8.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list) and payload:
            posts = payload
            break
    if not posts:
        return []

    out: list[dict[str, Any]] = []
    exclude_comic = not _wants_comic(query)
    skip_exts = {"webm", "mp4", "gif", "swf", "zip"}
    for post in posts:
        if not isinstance(post, dict):
            continue
        if exclude_comic and _is_comic_post(post):
            continue
        ext = str(post.get("file_ext") or "").lower()
        if ext in skip_exts:
            continue
        size_bytes = _safe_int(post.get("file_size")) or 0
        if size_bytes > 15_000_000 and post.get("large_file_url"):
            image_url = str(post.get("large_file_url") or "").strip()
        else:
            image_url = str(post.get("file_url") or post.get("large_file_url") or "").strip()
        if not image_url:
            continue
        post_id = post.get("id")
        out.append(
            {
                "image": image_url,
                "title": f"danbooru #{post_id}" if post_id is not None else "danbooru",
                "url": f"https://danbooru.donmai.us/posts/{post_id}" if post_id is not None else "",
                "width": post.get("image_width"),
                "height": post.get("image_height"),
                "thumbnail": str(post.get("preview_file_url") or "").strip(),
            }
        )
    return out


def _search_yandere(
    http: httpx.Client,
    query: str,
    *,
    page: int,
    page_size: int = 40,
) -> list[dict[str, Any]]:
    """Query Yande.re public JSON posts API for illustrated/anime references."""
    tag_list = _normalize_booru_tags(query, synonyms={}, max_tags=4)
    if not tag_list:
        return []
    limit = min(100, max(1, page_size))

    attempts = _booru_tag_attempts(tag_list, max_tags=4)

    posts: list[Any] = []
    exclude_comic = not _wants_comic(query)
    for attempt_tags in attempts:
        query_tags = [*attempt_tags, "-comic"] if exclude_comic else attempt_tags
        resp = http.get(
            "https://yande.re/post.json",
            params={"tags": " ".join(query_tags), "limit": str(limit), "page": str(page)},
            headers={"User-Agent": API_USER_AGENT},
            timeout=8.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list) and payload:
            posts = payload
            break
    if not posts:
        return []

    out: list[dict[str, Any]] = []
    skip_exts = {"webm", "mp4", "gif", "swf"}
    for post in posts:
        if not isinstance(post, dict):
            continue
        if exclude_comic and _is_comic_post(post):
            continue
        ext = str(post.get("file_ext") or "").lower()
        if ext in skip_exts:
            continue
        size_bytes = _safe_int(post.get("file_size")) or 0
        if size_bytes > 15_000_000 and post.get("sample_url"):
            image_url = str(post.get("sample_url") or "").strip()
        else:
            image_url = str(post.get("file_url") or post.get("sample_url") or "").strip()
        if not image_url:
            continue
        post_id = post.get("id")
        out.append(
            {
                "image": image_url,
                "title": f"yandere #{post_id}" if post_id is not None else "yandere",
                "url": f"https://yande.re/post/show/{post_id}" if post_id is not None else "",
                "width": post.get("width"),
                "height": post.get("height"),
                "thumbnail": str(post.get("preview_url") or "").strip(),
            }
        )
    return out


class CandidateStream:
    """Controllable breadth-first multi-source candidate stream.

    Yields ``ImageCandidate`` items page-by-page across backends and queries (page 1
    across all sources/queries before page 2+), and lets callers skip a low-yield
    query or slow/unproductive backend mid-stream.
    """

    def __init__(
        self,
        query: str,
        *,
        safesearch: str = "off",
        region: str = "wt-wt",
        extra_queries: list[str] | None = None,
        backends: tuple[str, ...] | list[str] = DEFAULT_BACKENDS,
        page_size: int = 100,
        max_pages_per_query: int = 6,
        max_candidates: int | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.query = query
        self.safesearch = safesearch
        self.region = region
        self.page_size = page_size
        self.max_pages_per_query = max(1, max_pages_per_query)
        self.max_candidates = max_candidates
        self._external_http = http_client

        self.queries: list[str] = [query]
        if extra_queries:
            for q in extra_queries:
                if q and q not in self.queries:
                    self.queries.append(q)

        self._requested_backends = [b.strip().lower() for b in backends if b and b.strip()]
        self._skip_query_flag = False
        self._skipped_backends: set[str] = set()
        self._current_backend: str = ""
        self._current_query: str = ""
        self._gen: Iterator[ImageCandidate] | None = None

    def skip_current_query(self) -> None:
        """Abandon remaining candidates from the current ``(backend, query, page)`` batch."""
        self._skip_query_flag = True

    def skip_current_backend(self, backend: str | None = None) -> None:
        """Skip all remaining pages/queries for ``backend`` (defaults to active backend)."""
        target = (backend or self._current_backend).strip().lower()
        if target:
            self._skipped_backends.add(target)
        self._skip_query_flag = True

    def __iter__(self) -> "CandidateStream":
        return self

    def __next__(self) -> ImageCandidate:
        if self._gen is None:
            self._gen = self._run()
        return next(self._gen)

    def _run(self) -> Iterator[ImageCandidate]:
        requested = list(self._requested_backends or DEFAULT_BACKENDS)
        needs_ddgs = any(b in DDGS_BACKENDS for b in requested)

        ddgs_cls: type[Any] | None = None
        params: Mapping[str, inspect.Parameter] = {}
        supports_page = True
        supports_backend = True
        if needs_ddgs:
            ddgs_cls = _import_ddgs()
            params = inspect.signature(ddgs_cls.images).parameters
            supports_page = _accepts_kwarg(params, "page")
            supports_backend = _accepts_kwarg(params, "backend")

        if supports_backend:
            backend_list: list[str | None] = list(requested)
        else:
            # Legacy or custom DDGS fake without a ``backend`` parameter: single ddgs pass.
            backend_list = [None]

        seen_urls: set[str] = set()
        yielded = 0
        any_query_succeeded = False
        first_error: Exception | None = None
        exhausted_pairs: set[tuple[str | None, str]] = set()
        redgifs_token_cache: dict[str, str] = {}

        owns_http = self._external_http is None
        http = self._external_http or httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0),
            follow_redirects=True,
        )
        ddgs_ctx = ddgs_cls() if ddgs_cls is not None else nullcontext(None)
        try:
            with ddgs_ctx as ddgs_client:
                max_rounds = self.max_pages_per_query if supports_page else 1
                for page in range(1, max_rounds + 1):
                    any_active_this_round = False
                    for backend in backend_list:
                        backend_key = (backend or "duckduckgo").lower()
                        if backend_key in self._skipped_backends:
                            continue

                        for current_query in self.queries:
                            if backend_key in self._skipped_backends:
                                break
                            if (backend, current_query) in exhausted_pairs:
                                continue

                            any_active_this_round = True
                            self._current_backend = backend_key
                            self._current_query = current_query
                            self._skip_query_flag = False

                            try:
                                if backend == "openverse":
                                    raw_results = _search_openverse(
                                        http,
                                        current_query,
                                        safesearch=self.safesearch,
                                        page=page,
                                        page_size=20,
                                    )
                                elif backend == "wikimedia":
                                    raw_results = _search_wikimedia(
                                        http,
                                        current_query,
                                        page=page,
                                        page_size=25,
                                    )
                                elif backend == "pornpics":
                                    raw_results = _search_pornpics(
                                        http,
                                        current_query,
                                        page=page,
                                        page_size=20,
                                    )
                                elif backend == "redgifs":
                                    raw_results = _search_redgifs(
                                        http,
                                        current_query,
                                        page=page,
                                        page_size=40,
                                        token_cache=redgifs_token_cache,
                                    )
                                elif backend == "erome":
                                    raw_results = _search_erome(
                                        http,
                                        current_query,
                                        page=page,
                                        max_albums=6,
                                    )
                                elif backend == "xhamster":
                                    raw_results = _search_xhamster(
                                        http,
                                        current_query,
                                        page=page,
                                    )
                                elif backend == "e621":
                                    raw_results = _search_e621(
                                        http,
                                        current_query,
                                        page=page,
                                        page_size=40,
                                    )
                                elif backend == "danbooru":
                                    raw_results = _search_danbooru(
                                        http,
                                        current_query,
                                        page=page,
                                        page_size=40,
                                    )
                                elif backend == "yandere":
                                    raw_results = _search_yandere(
                                        http,
                                        current_query,
                                        page=page,
                                        page_size=40,
                                    )
                                elif supports_page:
                                    raw_results = _call_images_api(
                                        ddgs_client,
                                        params,
                                        current_query=current_query,
                                        region=self.region,
                                        safesearch=self.safesearch,
                                        max_results=self.page_size,
                                        page=page,
                                        backend=backend,
                                    )
                                else:
                                    legacy_limit = 500
                                    if self.max_candidates is not None:
                                        legacy_limit = min(legacy_limit, self.max_candidates - yielded)
                                        if legacy_limit <= 0:
                                            return
                                    raw_results = _call_images_api(
                                        ddgs_client,
                                        params,
                                        current_query=current_query,
                                        region=self.region,
                                        safesearch=self.safesearch,
                                        max_results=legacy_limit,
                                        backend=backend,
                                    )
                                any_query_succeeded = True
                            except Exception as exc:
                                if first_error is None:
                                    first_error = exc
                                exhausted_pairs.add((backend, current_query))
                                continue

                            if not raw_results:
                                exhausted_pairs.add((backend, current_query))
                                continue

                            new_in_page = 0
                            for item in raw_results:
                                if self._skip_query_flag or backend_key in self._skipped_backends:
                                    break
                                url = (item.get("image") or "").strip()
                                if not url or url in seen_urls:
                                    continue
                                seen_urls.add(url)
                                new_in_page += 1
                                yielded += 1
                                yield ImageCandidate(
                                    url=url,
                                    title=(item.get("title") or "").strip(),
                                    source=(item.get("url") or item.get("source") or "").strip(),
                                    width=_safe_int(item.get("width")),
                                    height=_safe_int(item.get("height")),
                                    thumbnail=(item.get("thumbnail") or "").strip(),
                                    search_query=current_query,
                                    backend=backend_key,
                                )
                                if self.max_candidates is not None and yielded >= self.max_candidates:
                                    return
                                if self._skip_query_flag or backend_key in self._skipped_backends:
                                    break

                            if new_in_page == 0 and not self._skip_query_flag:
                                exhausted_pairs.add((backend, current_query))

                    if not any_active_this_round:
                        break
        finally:
            if owns_http:
                http.close()

        if not any_query_succeeded and first_error is not None:
            raise SearchBackendError(
                f"Image search failed for query {self.query!r}: {first_error}"
            ) from first_error


def iter_search_images(
    query: str,
    *,
    safesearch: str = "off",
    region: str = "wt-wt",
    extra_queries: list[str] | None = None,
    backends: tuple[str, ...] | list[str] = DEFAULT_BACKENDS,
    page_size: int = 100,
    max_pages_per_query: int = 6,
    max_candidates: int | None = None,
    http_client: httpx.Client | None = None,
) -> CandidateStream:
    """Return a breadth-first multi-source ``CandidateStream`` iterator."""
    return CandidateStream(
        query,
        safesearch=safesearch,
        region=region,
        extra_queries=extra_queries,
        backends=backends,
        page_size=page_size,
        max_pages_per_query=max_pages_per_query,
        max_candidates=max_candidates,
        http_client=http_client,
    )


def search_images(
    query: str,
    *,
    max_results: int = 100,
    safesearch: str = "off",
    region: str = "wt-wt",
    extra_queries: list[str] | None = None,
) -> list[ImageCandidate]:
    """Collect up to ``max_results`` deduplicated candidates across queries."""
    return list(
        iter_search_images(
            query,
            safesearch=safesearch,
            region=region,
            extra_queries=extra_queries,
            max_candidates=max_results,
        )
    )


def _safe_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
