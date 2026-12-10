"""Multi-source image search with breadth-first pagination and adaptive source switchover."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import inspect
from typing import Any, Iterator

import httpx


DEFAULT_BACKENDS: tuple[str, ...] = ("duckduckgo", "bing", "openverse", "wikimedia")
DDGS_BACKENDS: frozenset[str] = frozenset({"duckduckgo", "bing"})
API_USER_AGENT = "ReferenceFinder/0.1 (local visual reference CLI)"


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
        ddgs_cls = _import_ddgs()
        params = inspect.signature(ddgs_cls.images).parameters
        supports_page = _accepts_kwarg(params, "page")
        supports_backend = _accepts_kwarg(params, "backend")

        if supports_backend:
            backend_list: list[str | None] = list(self._requested_backends or DEFAULT_BACKENDS)
        else:
            # Legacy or custom DDGS fake without a ``backend`` parameter: single ddgs pass.
            backend_list = [None]

        seen_urls: set[str] = set()
        yielded = 0
        any_query_succeeded = False
        first_error: Exception | None = None
        exhausted_pairs: set[tuple[str | None, str]] = set()

        owns_http = self._external_http is None
        http = self._external_http or httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0),
            follow_redirects=True,
        )
        try:
            with ddgs_cls() as ddgs_client:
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
