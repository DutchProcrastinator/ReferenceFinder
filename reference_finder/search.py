"""Image search providers with pagination across query variations (DuckDuckGo via ddgs)."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Iterator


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
    """Raised when the search backend cannot be imported or fails on initial search."""


def _import_ddgs() -> type[Any]:
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]

        return DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore[import-not-found]

            return DDGS
        except ImportError as exc:
            raise SearchBackendError(
                "Missing 'ddgs' package. Install dependencies with: pip install -r requirements.txt"
            ) from exc


def _call_images_api(
    client: Any,
    params: Any,
    *,
    current_query: str,
    region: str,
    safesearch: str,
    max_results: int | None,
    page: int | None = None,
) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {}
    if "query" in params:
        kwargs["query"] = current_query
    elif "keywords" in params:
        kwargs["keywords"] = current_query

    if "region" in params:
        kwargs["region"] = region
    if "safesearch" in params:
        kwargs["safesearch"] = safesearch
    if "max_results" in params and max_results is not None:
        kwargs["max_results"] = max_results
    if page is not None and "page" in params:
        kwargs["page"] = page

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
    page_size: int = 50,
    max_pages_per_query: int = 12,
    max_candidates: int | None = None,
) -> Iterator[ImageCandidate]:
    """Stream deduplicated ``ImageCandidate`` results page-by-page across queries.

    Continues paginating until all query variations are exhausted (or ``max_candidates``
    is reached, if specified).
    """
    ddgs_cls = _import_ddgs()
    params = inspect.signature(ddgs_cls.images).parameters
    supports_page = "page" in params

    queries = [query]
    if extra_queries:
        for q in extra_queries:
            if q and q not in queries:
                queries.append(q)

    seen_urls: set[str] = set()
    yielded = 0
    any_query_succeeded = False

    with ddgs_cls() as client:
        for q_idx, current_query in enumerate(queries):
            if supports_page:
                for page in range(1, max_pages_per_query + 1):
                    try:
                        raw_results = _call_images_api(
                            client,
                            params,
                            current_query=current_query,
                            region=region,
                            safesearch=safesearch,
                            max_results=page_size,
                            page=page,
                        )
                        any_query_succeeded = True
                    except Exception as exc:
                        if not any_query_succeeded and q_idx == 0 and page == 1:
                            raise SearchBackendError(
                                f"Image search failed for query {current_query!r}: {exc}"
                            ) from exc
                        break

                    if not raw_results:
                        break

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
                        break
            else:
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
                    )
                    any_query_succeeded = True
                except Exception as exc:
                    if not any_query_succeeded and q_idx == 0:
                        raise SearchBackendError(
                            f"Image search failed for query {current_query!r}: {exc}"
                        ) from exc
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
