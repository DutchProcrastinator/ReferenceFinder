"""Image search providers with pagination across query variations and backends (via ddgs)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import inspect
from typing import Any, Iterator


DEFAULT_BACKENDS: tuple[str, ...] = ("duckduckgo", "bing")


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


def iter_search_images(
    query: str,
    *,
    safesearch: str = "off",
    region: str = "wt-wt",
    extra_queries: list[str] | None = None,
    backends: tuple[str, ...] | list[str] = DEFAULT_BACKENDS,
    page_size: int = 100,
    max_pages_per_query: int = 12,
    max_candidates: int | None = None,
) -> Iterator[ImageCandidate]:
    """Stream deduplicated ``ImageCandidate`` results page-by-page across backends and queries.

    Continues paginating until all backends and query variations are exhausted
    (or ``max_candidates`` is reached, if specified).
    """
    ddgs_cls = _import_ddgs()
    params = inspect.signature(ddgs_cls.images).parameters
    supports_page = _accepts_kwarg(params, "page")
    supports_backend = _accepts_kwarg(params, "backend")

    queries = [query]
    if extra_queries:
        for q in extra_queries:
            if q and q not in queries:
                queries.append(q)

    backend_list: list[str | None] = (
        [b.strip() for b in backends if b and b.strip()] if supports_backend else [None]
    )
    if not backend_list:
        backend_list = [None]

    seen_urls: set[str] = set()
    yielded = 0
    any_query_succeeded = False
    first_error: Exception | None = None

    with ddgs_cls() as client:
        for backend in backend_list:
            if supports_page:
                # Breadth-first across queries: fetch high-relevance page 1 for every query
                # variation before digging into lower-relevance deeper pages (2..N).
                exhausted_queries: set[str] = set()
                for page in range(1, max_pages_per_query + 1):
                    if len(exhausted_queries) >= len(queries):
                        break
                    for current_query in queries:
                        if current_query in exhausted_queries:
                            continue
                        try:
                            raw_results = _call_images_api(
                                client,
                                params,
                                current_query=current_query,
                                region=region,
                                safesearch=safesearch,
                                max_results=page_size,
                                page=page,
                                backend=backend,
                            )
                            any_query_succeeded = True
                        except Exception as exc:
                            if first_error is None:
                                first_error = exc
                            exhausted_queries.add(current_query)
                            continue

                        if not raw_results:
                            exhausted_queries.add(current_query)
                            continue

                        new_in_page = 0
                        for item in raw_results:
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
                            )
                            if max_candidates is not None and yielded >= max_candidates:
                                return

                        if new_in_page == 0:
                            exhausted_queries.add(current_query)
            else:
                for current_query in queries:
                    legacy_limit = 500
                    if max_candidates is not None:
                        legacy_limit = min(legacy_limit, max_candidates - yielded)
                        if legacy_limit <= 0:
                            return
                    try:
                        raw_results = _call_images_api(
                            client,
                            params,
                            current_query=current_query,
                            region=region,
                            safesearch=safesearch,
                            max_results=legacy_limit,
                            backend=backend,
                        )
                        any_query_succeeded = True
                    except Exception as exc:
                        if first_error is None:
                            first_error = exc
                        continue

                    for item in raw_results:
                        url = (item.get("image") or "").strip()
                        if not url or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        yielded += 1
                        yield ImageCandidate(
                            url=url,
                            title=(item.get("title") or "").strip(),
                            source=(item.get("url") or item.get("source") or "").strip(),
                            width=_safe_int(item.get("width")),
                            height=_safe_int(item.get("height")),
                            thumbnail=(item.get("thumbnail") or "").strip(),
                            search_query=current_query,
                        )
                        if max_candidates is not None and yielded >= max_candidates:
                            return

    if not any_query_succeeded and first_error is not None:
        raise SearchBackendError(
            f"Image search failed for query {query!r}: {first_error}"
        ) from first_error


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
