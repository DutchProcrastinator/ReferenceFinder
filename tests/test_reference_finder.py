"""Unit tests for ReferenceFinder (fully offline using mocks and synthetic images)."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx
from PIL import Image, ImageDraw

from reference_finder import banlist, cli, describer, downloader, gui, llm_utils, search, vl_judge


def make_png_bytes(
    width: int = 512,
    height: int = 512,
    color: tuple[int, ...] = (220, 40, 40),
    mode: str = "RGB",
    pattern: int = 0,
) -> bytes:
    """Create a valid in-memory PNG image with distinct geometry for dHash testing."""
    img = Image.new(mode, (width, height), color)
    draw = ImageDraw.Draw(img)
    if pattern == 0:
        draw.rectangle([width // 4, height // 4, width * 3 // 4, height * 3 // 4], fill=(20, 20, 20))
    elif pattern == 1:
        draw.ellipse([width // 6, height // 3, width * 5 // 6, height * 2 // 3], fill=(240, 240, 240))
    elif pattern == 2:
        draw.polygon([(width // 2, 20), (width - 20, height - 20), (20, height - 20)], fill=(10, 120, 220))
    else:
        draw.line([(0, 0), (width, height)], fill=(255, 255, 0), width=16)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class SearchTests(unittest.TestCase):
    def test_iter_search_images_paginates_and_expands_queries(self) -> None:
        calls: list[tuple[str, int]] = []

        class FakeDDGSPaginated:
            def __enter__(self) -> "FakeDDGSPaginated":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def images(
                self,
                query: str,
                region: str = "wt-wt",
                safesearch: str = "moderate",
                max_results: int | None = None,
                page: int = 1,
            ) -> list[dict[str, object]]:
                calls.append((query, page))
                if query == "dildo" and page == 1:
                    return [
                        {"image": "https://example.com/p1_a.jpg"},
                        {"image": "https://example.com/p1_b.jpg"},
                    ]
                if query == "dildo" and page == 2:
                    return [{"image": "https://example.com/p2_a.jpg"}]
                if query == "dildo isolated" and page == 1:
                    return [
                        {"image": "https://example.com/p1_a.jpg"},  # duplicate across query
                        {"image": "https://example.com/iso_1.jpg"},
                    ]
                return []

        with patch("reference_finder.search._import_ddgs", return_value=FakeDDGSPaginated):
            results = list(
                search.iter_search_images(
                    "dildo",
                    safesearch="off",
                    extra_queries=["dildo isolated"],
                    page_size=2,
                )
            )

        # Breadth-first: page 1 of every query before page 2+.
        self.assertEqual(
            [r.url for r in results],
            [
                "https://example.com/p1_a.jpg",
                "https://example.com/p1_b.jpg",
                "https://example.com/iso_1.jpg",
                "https://example.com/p2_a.jpg",
            ],
        )
        self.assertEqual(calls[:3], [("dildo", 1), ("dildo isolated", 1), ("dildo", 2)])

    def test_search_images_supports_legacy_keywords_signature(self) -> None:
        captured: dict[str, object] = {}

        class FakeDDGSKeywords:
            def __enter__(self) -> "FakeDDGSKeywords":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def images(
                self,
                keywords: str,
                region: str = "wt-wt",
                safesearch: str = "moderate",
                max_results: int | None = None,
            ) -> list[dict[str, object]]:
                captured["keywords"] = keywords
                captured["safesearch"] = safesearch
                return [{"image": "https://example.com/legacy.jpg"}]

        with patch("reference_finder.search._import_ddgs", return_value=FakeDDGSKeywords):
            results = search.search_images("test", safesearch="off")

        self.assertEqual(captured["keywords"], "test")
        self.assertEqual(captured["safesearch"], "off")
        self.assertEqual(len(results), 1)

    def test_iter_search_images_forwards_kwargs_paginates_and_uses_multiple_backends(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeDDGSKwargs:
            def __enter__(self) -> "FakeDDGSKwargs":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def images(self, query: str, **kwargs: object) -> list[dict[str, object]]:
                calls.append({"query": query, **kwargs})
                backend = kwargs.get("backend")
                page = kwargs.get("page")
                if backend == "duckduckgo" and page == 1:
                    return [{"image": "https://example.com/ddg_p1.jpg"}]
                if backend == "duckduckgo" and page == 2:
                    return [{"image": "https://example.com/ddg_p2.jpg"}]
                if backend == "bing" and page == 1:
                    return [
                        {"image": "https://example.com/ddg_p1.jpg"},  # duplicate across backend
                        {"image": "https://example.com/bing_p1.jpg"},
                    ]
                return []

        def api_handler(request: httpx.Request) -> httpx.Response:
            if "api.openverse.org" in str(request.url):
                if request.url.params.get("page") == "1":
                    return httpx.Response(
                        200,
                        json={"results": [{"url": "https://example.com/ov_p1.jpg", "title": "mug"}]},
                    )
                return httpx.Response(200, json={"results": []})
            if "commons.wikimedia.org" in str(request.url):
                if request.url.params.get("gsroffset") == "0":
                    return httpx.Response(
                        200,
                        json={
                            "query": {
                                "pages": {
                                    "1": {
                                        "title": "File:Mug.jpg",
                                        "imageinfo": [
                                            {"url": "https://example.com/wm_p1.jpg", "mime": "image/jpeg"}
                                        ],
                                    }
                                }
                            }
                        },
                    )
                return httpx.Response(200, json={"query": {"pages": {}}})
            return httpx.Response(404)

        mock_http = httpx.Client(transport=httpx.MockTransport(api_handler))
        with patch("reference_finder.search._import_ddgs", return_value=FakeDDGSKwargs):
            results = list(
                search.iter_search_images("coffee mug", safesearch="off", http_client=mock_http)
            )
        mock_http.close()

        # Breadth-first across all 4 sources: page 1 of ddg -> bing -> openverse -> wikimedia, then page 2.
        self.assertEqual(
            [r.url for r in results],
            [
                "https://example.com/ddg_p1.jpg",
                "https://example.com/bing_p1.jpg",
                "https://example.com/ov_p1.jpg",
                "https://example.com/wm_p1.jpg",
                "https://example.com/ddg_p2.jpg",
            ],
        )
        self.assertEqual([r.backend for r in results], ["duckduckgo", "bing", "openverse", "wikimedia", "duckduckgo"])
        # Verify safesearch, max_results, page, and both ddgs backends were forwarded despite **kwargs signature.
        self.assertTrue(any(c.get("backend") == "duckduckgo" and c.get("page") == 2 for c in calls))
        self.assertTrue(any(c.get("backend") == "bing" and c.get("page") == 1 for c in calls))
        self.assertTrue(all(c.get("safesearch") == "off" for c in calls))
        self.assertTrue(all(c.get("max_results") == 100 for c in calls))

    def test_candidate_stream_skip_current_query_and_backend(self) -> None:
        class FakeDDGSMulti:
            def __enter__(self) -> "FakeDDGSMulti":
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def images(self, query: str, **kwargs: object) -> list[dict[str, object]]:
                backend = kwargs.get("backend")
                page = kwargs.get("page")
                if page != 1:
                    return []
                if backend == "duckduckgo" and query == "q1":
                    return [
                        {"image": "https://example.com/ddg_q1_1.jpg"},
                        {"image": "https://example.com/ddg_q1_2.jpg"},
                        {"image": "https://example.com/ddg_q1_3.jpg"},
                    ]
                if backend == "duckduckgo" and query == "q2":
                    return [{"image": "https://example.com/ddg_q2_1.jpg"}]
                if backend == "bing" and query == "q1":
                    return [{"image": "https://example.com/bing_q1_1.jpg"}]
                if backend == "bing" and query == "q2":
                    return [{"image": "https://example.com/bing_q2_1.jpg"}]
                return []

        with patch("reference_finder.search._import_ddgs", return_value=FakeDDGSMulti):
            stream = search.iter_search_images(
                "q1",
                extra_queries=["q2"],
                backends=("duckduckgo", "bing"),
            )
            first = next(stream)
            self.assertEqual(first.url, "https://example.com/ddg_q1_1.jpg")
            # Skip rest of q1 on duckduckgo -> next item should jump straight to q2 on duckduckgo.
            stream.skip_current_query()
            second = next(stream)
            self.assertEqual(second.url, "https://example.com/ddg_q2_1.jpg")
            # Now skip duckduckgo -> moves to bing q1; skip bing backend -> stream ends cleanly.
            third = next(stream)
            self.assertEqual(third.url, "https://example.com/bing_q1_1.jpg")
            stream.skip_current_backend("bing")
            self.assertEqual(list(stream), [])

    def test_patch_ddgs_duckduckgo_headers_strips_connection_header(self) -> None:
        import sys
        from types import ModuleType

        class FakeDuckduckgoImages:
            headers_update = {"Accept": "*/*", "Connection": "keep-alive", "Referer": "https://duckduckgo.com/"}

        fake_mod = ModuleType("ddgs.engines.duckduckgo_images")
        fake_mod.DuckduckgoImages = FakeDuckduckgoImages  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"ddgs.engines.duckduckgo_images": fake_mod}):
            search._patch_ddgs_duckduckgo_headers()

        self.assertNotIn("Connection", FakeDuckduckgoImages.headers_update)
        self.assertIn("Accept", FakeDuckduckgoImages.headers_update)


class DownloaderTests(unittest.TestCase):
    def test_validate_and_prepare_image_filters(self) -> None:
        small = make_png_bytes(200, 200)
        ok_small, reason = downloader.validate_and_prepare_image("https://x/s.png", small, min_size=400)
        self.assertIsNone(ok_small)
        self.assertIn("too small", reason or "")

        banner = make_png_bytes(2000, 400)
        ok_banner, reason = downloader.validate_and_prepare_image("https://x/b.png", banner, min_size=400)
        self.assertIsNone(ok_banner)
        self.assertIn("extreme aspect ratio", reason or "")

        valid_rgba = make_png_bytes(500, 500, color=(200, 80, 40, 128), mode="RGBA")
        prepared, reason = downloader.validate_and_prepare_image("https://x/ok.png", valid_rgba, min_size=400)
        self.assertIsNone(reason)
        assert prepared is not None
        self.assertEqual(prepared.extension, ".png")
        self.assertEqual(prepared.preview_mime, "image/png")

    def test_download_candidate_checks_http_and_duplicates(self) -> None:
        img1 = make_png_bytes(500, 500, pattern=0)
        img2 = make_png_bytes(500, 500, pattern=1)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/html":
                return httpx.Response(200, headers={"content-type": "text/html"}, text="<html></html>")
            if request.url.path == "/404":
                return httpx.Response(404)
            if request.url.path == "/img1.png":
                return httpx.Response(200, headers={"content-type": "image/png"}, content=img1)
            return httpx.Response(200, headers={"content-type": "image/png"}, content=img2)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        seen_sha: set[str] = set()
        seen_dhash: list[int] = []

        res_html, reason_html = downloader.download_candidate(client, "https://example.com/html")
        self.assertIsNone(res_html)
        self.assertIn("non-image", reason_html or "")

        res_404, reason_404 = downloader.download_candidate(client, "https://example.com/404")
        self.assertIsNone(res_404)
        self.assertEqual(reason_404, "HTTP 404")

        first, err = downloader.download_candidate(
            client, "https://example.com/img1.png", seen_sha256=seen_sha, seen_dhashes=seen_dhash
        )
        self.assertIsNone(err)
        assert first is not None
        seen_sha.add(first.sha256)
        seen_dhash.append(first.dhash)

        dup, err_dup = downloader.download_candidate(
            client, "https://example.com/img1.png", seen_sha256=seen_sha, seen_dhashes=seen_dhash
        )
        self.assertIsNone(dup)
        self.assertEqual(err_dup, "exact duplicate")

        second, err2 = downloader.download_candidate(
            client, "https://example.com/img2.png", seen_sha256=seen_sha, seen_dhashes=seen_dhash
        )
        self.assertIsNone(err2)
        self.assertIsNotNone(second)


class DescriberTests(unittest.TestCase):
    def test_describer_reuses_vl_model_by_default_and_unloads_explicit_desc_model(self) -> None:
        unload_calls: list[dict[str, object]] = []
        pull_calls: list[dict[str, object]] = []
        requested_models: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "huihui_ai/qwen3-vl-abliterated:8b-instruct"},
                        ]
                    },
                )
            if request.url.path == "/api/pull":
                pull_calls.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, text=json.dumps({"status": "success"}) + "\n")
            if request.url.path == "/api/generate":
                unload_calls.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, json={"done": True})
            body = json.loads(request.content.decode("utf-8"))
            self.assertEqual(body.get("reasoning_effort"), "none")
            requested_models.append(body["model"])
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "visual_description": "Cylindrical smooth toy with rounded tip and flared base.",
                                        "exclude_lookalikes": "Reject vibrators with buttons, cords, or rabbit arms.",
                                        "require_single_item": True,
                                        "orientation_rule": "Tip at top edge, base at bottom edge.",
                                        "search_queries": ["dildo white background", "single dildo"],
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        # Default: reuses active VL model without pulling or unloading a second model.
        spec = describer.generate_subject_spec(
            "dildo",
            api_base="http://localhost:11434/v1",
            vl_model="huihui_ai/qwen3-vl-abliterated:8b-instruct",
            exclude_override="bullet toys",
            client=client,
        )
        self.assertEqual(spec.used_model, "huihui_ai/qwen3-vl-abliterated:8b-instruct")
        self.assertFalse(spec.unloaded)
        self.assertFalse(spec.used_fallback)
        self.assertEqual(pull_calls, [])
        self.assertEqual(unload_calls, [])
        self.assertIn("rounded tip", spec.visual_description)
        self.assertIn("vibrators", spec.exclude_lookalikes)
        self.assertIn("bullet toys", spec.exclude_lookalikes)
        self.assertEqual(spec.orientation_rule, "Tip at top edge, base at bottom edge.")

        # Explicit --desc-model: auto-pulls if missing and unloads via keep_alive: 0.
        spec_custom = describer.generate_subject_spec(
            "dildo",
            api_base="http://localhost:11434/v1",
            desc_model=llm_utils.DEFAULT_DESC_MODEL,
            vl_model="huihui_ai/qwen3-vl-abliterated:8b-instruct",
            client=client,
        )
        self.assertEqual(spec_custom.used_model, llm_utils.DEFAULT_DESC_MODEL)
        self.assertTrue(spec_custom.unloaded)
        self.assertEqual(pull_calls, [{"model": llm_utils.DEFAULT_DESC_MODEL, "stream": True}])
        self.assertEqual(unload_calls, [{"model": llm_utils.DEFAULT_DESC_MODEL, "keep_alive": 0}])
        self.assertEqual(
            requested_models,
            ["huihui_ai/qwen3-vl-abliterated:8b-instruct", llm_utils.DEFAULT_DESC_MODEL],
        )

    def test_describer_falls_back_to_vl_model_on_small_model_refusal(self) -> None:
        tried_models: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "qwen3:1.7b"},
                            {"name": "huihui_ai/qwen3-vl-abliterated:8b-instruct"},
                        ]
                    },
                )
            if request.url.path == "/api/generate":
                return httpx.Response(200, json={"done": True})
            body = json.loads(request.content.decode("utf-8"))
            tried_models.append(body["model"])
            if body["model"] == "qwen3:1.7b":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "I cannot assist with explicit content."}}]},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "visual_description": "Clear visual spec from uncensored model.",
                                        "require_single_item": True,
                                        "orientation_rule": "Tip at top, base at bottom.",
                                        "search_queries": ["dildo studio"],
                                    }
                                )
                            }
                        }
                    ]
                },
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        spec = describer.generate_subject_spec(
            "dildo",
            desc_model="qwen3:1.7b",
            vl_model="huihui_ai/qwen3-vl-abliterated:8b-instruct",
            client=client,
        )
        self.assertEqual(tried_models, ["qwen3:1.7b", "huihui_ai/qwen3-vl-abliterated:8b-instruct"])
        self.assertEqual(spec.used_model, "huihui_ai/qwen3-vl-abliterated:8b-instruct")

    def test_scene_mode_spec_and_judge_prompt_allow_people_without_product_queries(self) -> None:
        fallback = describer.fallback_subject_spec("bukkake", allow_people=True, require_single_item=False)
        self.assertEqual(fallback.subject_type, "person_or_scene")
        self.assertTrue(fallback.allow_people)
        self.assertFalse(any("white background" in q for q in fallback.search_queries))
        self.assertFalse(any("isolated" in q for q in fallback.search_queries))

        scene_prompt = vl_judge.build_judge_prompt("bukkake", subject_spec=fallback)
        self.assertNotIn('"people":false', scene_prompt)
        self.assertNotIn('"top_at"', scene_prompt)
        self.assertIn("glasses", scene_prompt)
        self.assertIn("cropped", scene_prompt)

        obj_fallback = describer.fallback_subject_spec("dildo")
        obj_prompt = vl_judge.build_judge_prompt("dildo", subject_spec=obj_fallback)
        self.assertIn('"people":false', obj_prompt)
        self.assertIn('"top_at"', obj_prompt)
        self.assertIn("vibration wave arcs", obj_prompt)
        self.assertIn("completely still", obj_prompt)
        self.assertIn("lifestyle scenery", obj_prompt)


class VLJudgeTests(unittest.TestCase):
    def test_extract_json_handles_think_tags_and_fences(self) -> None:
        raw = (
            "<think>checking image</think>\n"
            "```json\n"
            '{"matches_subject": true, "has_text": false, "single_reference": true, '
            '"correct_orientation": true, "is_clear": true, "clean_background": true, '
            '"score": 9, "reason": "sharp studio shot"}\n'
            "```"
        )
        parsed = llm_utils.extract_json_object(raw)
        assert parsed is not None
        self.assertEqual(parsed["score"], 9)
        self.assertFalse(parsed["has_text"])

    def test_evaluate_enforces_no_text_single_reference_and_orientation(self) -> None:
        verdicts_queue = iter(
            [
                {
                    "matches_subject": True,
                    "has_text": False,
                    "single_reference": True,
                    "correct_orientation": True,
                    "is_clear": True,
                    "clean_background": True,
                    "score": 9,
                    "reason": "clean upright single item",
                },
                {
                    "matches_subject": True,
                    "has_text": True,
                    "single_reference": True,
                    "correct_orientation": True,
                    "is_clear": True,
                    "clean_background": True,
                    "score": 10,
                    "reason": "contains product label text",
                },
                {
                    "matches_subject": True,
                    "has_text": False,
                    "single_reference": False,
                    "correct_orientation": True,
                    "is_clear": True,
                    "clean_background": True,
                    "score": 9,
                    "reason": "shows two dildos side by side",
                },
                {
                    "matches_subject": True,
                    "has_text": False,
                    "single_reference": True,
                    "correct_orientation": False,
                    "is_clear": True,
                    "clean_background": True,
                    "score": 9,
                    "reason": "lying horizontally instead of tip at top",
                },
                {
                    "depicted_item": "rabbit vibrator with buttons",
                    "is_excluded_lookalike": True,
                    "matches_subject": True,  # must be overridden to False by Python
                    "has_text": False,
                    "single_reference": True,
                    "top_part_location": "top",
                    "orientation": "upright",
                    "correct_orientation": True,
                    "is_clear": True,
                    "clean_background": True,
                    "score": 9,
                    "reason": "has control buttons and stimulator arm",
                },
                {
                    "depicted_item": "silicone dildo",
                    "is_excluded_lookalike": False,
                    "matches_subject": True,
                    "has_text": False,
                    "single_reference": True,
                    "top_part_location": "bottom",
                    "orientation": "upside_down",
                    "correct_orientation": True,  # yes-bias; must be overridden to False
                    "is_clear": True,
                    "clean_background": True,
                    "score": 9,
                    "reason": "tip pointing downward",
                },
                {
                    "item": "silicone dildo",
                    "lookalike": False,
                    "match": True,
                    "text": False,
                    "single": True,
                    "people": False,
                    "top_at": "top",
                    "orient": "upright",
                    "upright": True,
                    "clear": True,
                    "clean_bg": True,
                    "score": 9,
                    "reason": "clean upright shot",
                },
                {
                    "item": "woman holding dildo",
                    "lookalike": False,
                    "match": True,
                    "text": False,
                    "single": True,
                    "people": True,
                    "top_at": "top",
                    "orient": "upright",
                    "upright": True,
                    "clear": True,
                    "clean_bg": True,
                    "score": 9,
                    "reason": "person holding item",
                },
                {
                    "item": "woman holding dildo",
                    "lookalike": False,
                    "match": True,
                    "text": False,
                    "single": True,
                    "people": True,
                    "top_at": "top",
                    "orient": "upright",
                    "upright": True,
                    "clear": True,
                    "clean_bg": True,
                    "score": 9,
                    "reason": "person holding item",
                },
                {
                    "item": "vibrator with wave lines",
                    "lookalike": False,
                    "match": True,
                    "text": False,
                    "effects": True,
                    "single": True,
                    "people": False,
                    "top_at": "top",
                    "orient": "upright",
                    "upright": True,
                    "clear": True,
                    "clean_bg": True,
                    "score": 9,
                    "reason": "graphic vibration lines added",
                },
                {
                    "item": "woman face no cum",
                    "lookalike": False,
                    "match": True,
                    "desc_obs": "no cum visible on face",
                    "desc_score": 2,
                    "desc_match": False,
                    "text": False,
                    "effects": False,
                    "single": True,
                    "orient": "upright",
                    "upright": True,
                    "clear": True,
                    "clean_bg": True,
                    "score": 8,
                    "reason": "no cum visible on face",
                },
                {
                    "item": "woman face tiny drop",
                    "lookalike": False,
                    "match": True,
                    "desc_obs": "tiny drop on lip only",
                    "desc_score": 6,
                    "desc_match": True,  # yes-bias; desc_score < 8 must reject!
                    "text": False,
                    "effects": False,
                    "single": True,
                    "orient": "upright",
                    "upright": True,
                    "clear": True,
                    "clean_bg": True,
                    "score": 8,
                    "reason": "very small amount only",
                },
                {
                    "item": "woman face heavy cum",
                    "lookalike": False,
                    "match": True,
                    "desc_obs": "heavy thick coverage across face",
                    "desc_score": 9,
                    "desc_match": True,
                    "text": False,
                    "effects": False,
                    "single": True,
                    "orient": "upright",
                    "upright": True,
                    "clear": True,
                    "clean_bg": True,
                    "score": 9,
                    "reason": "abundant coverage matches description",
                },
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "huihui_ai/qwen3-vl-abliterated:8b-instruct"}]},
                )
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "huihui_ai/qwen3-vl-abliterated:8b-instruct"}]},
                )
            body = json.loads(request.content.decode("utf-8"))
            prompt_text = body["messages"][0]["content"][0]["text"]
            self.assertIn("Rounded tip at top", prompt_text)
            if "refuse-case" in prompt_text:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"content": "I'm sorry, I can't assist with explicit content."}}
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(next(verdicts_queue))}}]},
            )

        spec = describer.SubjectSpec(
            query="dildo",
            visual_description="Single smooth toy.",
            orientation_rule="Rounded tip at top, base at bottom.",
            exclude_lookalikes="Reject vibrators with buttons or extra arms.",
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        with vl_judge.LocalVLJudge(api_base="http://localhost:11434/v1", client=client) as judge:
            ok = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertTrue(ok.accepted)

            has_text = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertFalse(has_text.accepted)
            self.assertTrue(has_text.has_text)

            two_items = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertFalse(two_items.accepted)
            self.assertFalse(two_items.single_reference)

            wrong_orient = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertFalse(wrong_orient.accepted)
            self.assertFalse(wrong_orient.correct_orientation)

            lookalike = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertFalse(lookalike.accepted)
            self.assertTrue(lookalike.is_excluded_lookalike)
            self.assertFalse(lookalike.matches_subject)

            upside_down = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertFalse(upside_down.accepted)
            self.assertFalse(upside_down.correct_orientation)
            self.assertEqual(upside_down.orientation, "upside_down")

            compact_ok = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertTrue(compact_ok.accepted)
            self.assertEqual(compact_ok.depicted_item, "silicone dildo")

            with_person_rejected = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertFalse(with_person_rejected.accepted)
            self.assertTrue(with_person_rejected.has_people)
            self.assertIn("people-present", cli._format_reject_flags(with_person_rejected))

            with_person_allowed = judge.evaluate(
                "ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec, allow_people=True
            )
            self.assertTrue(with_person_allowed.accepted)
            self.assertFalse(with_person_allowed.has_people)

            with_effects = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="dildo", subject_spec=spec)
            self.assertFalse(with_effects.accepted)
            self.assertTrue(with_effects.has_effects)
            self.assertIn("motion-or-effects", cli._format_reject_flags(with_effects))

            desc_spec = describer.SubjectSpec(
                query="facial",
                visual_description="Face with cum.",
                user_description="lots of cum on face, porn",
                orientation_rule="Rounded tip at top, base at bottom.",
                subject_type="person_or_scene",
                allow_people=True,
            )
            desc_fail = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="facial", subject_spec=desc_spec)
            self.assertFalse(desc_fail.accepted)
            self.assertFalse(desc_fail.matches_description)
            self.assertEqual(desc_fail.desc_score, 2)
            self.assertIn("desc-mismatch", cli._format_reject_flags(desc_fail))

            desc_weak = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="facial", subject_spec=desc_spec)
            self.assertFalse(desc_weak.accepted)
            self.assertFalse(desc_weak.matches_description)
            self.assertEqual(desc_weak.desc_score, 6)
            self.assertIn("desc-mismatch", cli._format_reject_flags(desc_weak))

            desc_strong = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="facial", subject_spec=desc_spec)
            self.assertTrue(desc_strong.accepted)
            self.assertTrue(desc_strong.matches_description)
            self.assertEqual(desc_strong.desc_score, 9)

            refused = judge.evaluate("ZmFrZQ==", "image/jpeg", subject="refuse-case", subject_spec=spec)
            self.assertFalse(refused.accepted)
            self.assertTrue(refused.refused)

    def test_resolve_model_enforces_strict_default_even_with_other_vision_models(self) -> None:
        pull_calls: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "gemma3:4b"}, {"name": "llava:7b"}]},
                )
            if request.url.path == "/api/pull":
                pull_calls.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, text=json.dumps({"status": "success"}) + "\n")
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with vl_judge.LocalVLJudge(
            api_base="http://localhost:11434/v1", auto_pull=False, client=client
        ) as strict_no_pull:
            with self.assertRaises(vl_judge.VLMConnectionError):
                strict_no_pull.resolve_model()

        with vl_judge.LocalVLJudge(
            api_base="http://localhost:11434/v1", auto_pull=True, client=client
        ) as strict_pull:
            resolved = strict_pull.resolve_model()
            self.assertEqual(resolved, llm_utils.DEFAULT_VL_MODEL)
        self.assertEqual(pull_calls, [{"model": llm_utils.DEFAULT_VL_MODEL, "stream": True}])

    def test_judge_unload_sends_keep_alive_zero(self) -> None:
        unload_calls: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/generate":
                unload_calls.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, json={"done": True})
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        with vl_judge.LocalVLJudge(
            api_base="http://localhost:11434/v1",
            model=llm_utils.DEFAULT_VL_MODEL,
            client=client,
        ) as judge:
            self.assertTrue(judge.unload())
        self.assertEqual(
            unload_calls,
            [{"model": llm_utils.DEFAULT_VL_MODEL, "keep_alive": 0}],
        )


class CLITests(unittest.TestCase):
    def test_slugify_folder_name_replaces_spaces_with_underscores(self) -> None:
        self.assertEqual(cli.slugify_folder_name("coffee mug"), "coffee_mug")
        self.assertEqual(cli.slugify_folder_name("Red  Coffee-Mug!"), "red_coffee_mug")

    def test_default_out_dir_is_images(self) -> None:
        args = cli.build_parser().parse_args(["coffee mug"])
        self.assertEqual(args.out_dir, Path("images"))

    def test_description_steers_search_queries_and_skips_bare_ambiguous_term(self) -> None:
        args = cli.build_parser().parse_args(["facial", "-d", "lots of cum on face, porn"])
        self.assertEqual(args.description, "lots of cum on face, porn")
        self.assertEqual(cli.slugify_folder_name(args.query), "facial")

        spec = describer.SubjectSpec(
            query="facial",
            visual_description="Explicit adult facial photograph with cum on face.",
            exclude_lookalikes="Reject spa/skincare facials and beauty masks.",
            subject_type="person_or_scene",
            allow_people=True,
            search_queries=["facial", "facial cumshot porn", "cum on face porn"],
        )
        primary, extras = cli._build_search_queries(
            args.query,
            search_query_override=None,
            user_description=args.description,
            subject_spec=spec,
            strict_no_bg=False,
        )
        self.assertEqual(primary, "facial cumshot porn")
        self.assertNotIn("facial", [primary, *extras])
        self.assertIn("cum on face porn", extras)
        self.assertIn("facial lots of cum on face porn", extras)

        prompt = describer.build_describer_prompt("facial", user_description=args.description)
        self.assertIn("lots of cum on face, porn", prompt)

    def test_gender_flag_aliases_and_scene_vs_object_behavior(self) -> None:
        self.assertEqual(describer.normalize_gender("female"), "female")
        self.assertEqual(describer.normalize_gender("male"), "male")
        self.assertEqual(describer.normalize_gender("both"), "any")
        self.assertEqual(describer.normalize_gender("trans female"), "trans-woman")
        self.assertEqual(describer.normalize_gender("trans-male"), "trans-man")
        with self.assertRaises(ValueError):
            describer.normalize_gender("invalid-value")

        default_args = cli.build_parser().parse_args(["facial"])
        self.assertEqual(default_args.gender, "female")

        short_args = cli.build_parser().parse_args(["portrait", "-g", "trans female"])
        self.assertEqual(short_args.gender, "trans-woman")

        both_args = cli.build_parser().parse_args(["portrait", "-g", "both"])
        self.assertEqual(both_args.gender, "any")

        # Object mode ignores gender completely.
        obj_spec = describer.fallback_subject_spec("coffee mug", gender="female")
        self.assertEqual(obj_spec.gender, "")
        self.assertNotIn("REQUIRED subject gender", vl_judge.build_judge_prompt("coffee mug", subject_spec=obj_spec))

        # Scene mode enforces gender unless 'any'.
        scene_spec = describer.fallback_subject_spec("portrait", allow_people=True, gender="trans-woman")
        self.assertEqual(scene_spec.gender, "trans-woman")
        self.assertIn(
            "REQUIRED subject gender: trans woman",
            vl_judge.build_judge_prompt("portrait", subject_spec=scene_spec),
        )
        any_spec = describer.fallback_subject_spec("portrait", allow_people=True, gender="any")
        self.assertEqual(any_spec.gender, "")
        self.assertNotIn("REQUIRED subject gender", vl_judge.build_judge_prompt("portrait", subject_spec=any_spec))

    def test_clean_existing_handles_externally_deleted_file_and_daemon_pool(self) -> None:
        pool = cli._DaemonPool(2, name_prefix="test")
        try:
            self.assertTrue(all(t.daemon for t in pool._workers))
            fut = pool.submit(lambda x: x * 2, 21)
            self.assertEqual(fut.result(timeout=2.0), 42)
        finally:
            pool.shutdown()

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "facial"
            target.mkdir()
            img_path = target / "001_vanish.png"
            img_path.write_bytes(make_png_bytes(500, 500, pattern=0))

            # Simulate the file disappearing right when read_bytes() is called.
            orig_read_bytes = Path.read_bytes

            def vanishing_read(self_path: Path) -> bytes:
                if self_path == img_path:
                    self_path.unlink(missing_ok=True)
                    raise FileNotFoundError(self_path)
                return orig_read_bytes(self_path)

            args = cli.build_parser().parse_args(["facial"])
            spec = describer.fallback_subject_spec("facial")
            with (
                patch.object(Path, "read_bytes", vanishing_read),
                patch("reference_finder.cli.LocalVLJudge.evaluate") as eval_mock,
            ):
                judge = vl_judge.LocalVLJudge()
                removed = cli._clean_existing_folder(target, judge, args, spec)
                judge.close()
            self.assertEqual(removed, 0)
            eval_mock.assert_not_called()

    def test_end_to_end_clean_existing_and_collect_target(self) -> None:
        img_existing_bad_text = make_png_bytes(500, 500, pattern=3)
        img_good_1 = make_png_bytes(500, 500, pattern=0)
        img_bad_two = make_png_bytes(500, 500, pattern=1)
        img_good_2 = make_png_bytes(500, 500, pattern=2)

        def dl_handler(request: httpx.Request) -> httpx.Response:
            mapping = {
                "/good1.png": img_good_1,
                "/bad_two.png": img_bad_two,
                "/good2.png": img_good_2,
            }
            content = mapping.get(request.url.path)
            if content is None:
                return httpx.Response(404)
            return httpx.Response(200, headers={"content-type": "image/png"}, content=content)

        candidates = [
            search.ImageCandidate(url="https://example.com/missing.png"),
            search.ImageCandidate(url="https://example.com/good1.png"),
            search.ImageCandidate(url="https://example.com/bad_two.png"),
            search.ImageCandidate(url="https://example.com/good2.png"),
        ]

        # Map each image's encoded preview to a deterministic verdict so concurrent
        # download + VLM workers always produce deterministic results.
        def _b64(raw: bytes) -> str:
            with Image.open(BytesIO(raw)) as im:
                return downloader.encode_preview(im)[0]

        verdict_by_b64 = {
            _b64(img_existing_bad_text): vl_judge.VLVerdict(
                False, True, True, True, True, True, True, 9, "text overlay"
            ),
            _b64(img_good_1): vl_judge.VLVerdict(
                True, True, False, True, True, True, True, 9, "clean single upright"
            ),
            _b64(img_bad_two): vl_judge.VLVerdict(
                False, True, False, False, True, True, True, 8, "two items shown"
            ),
            _b64(img_good_2): vl_judge.VLVerdict(
                True, True, False, True, True, True, True, 8, "sharp upright"
            ),
        }

        def fake_evaluate(image_b64: str, *args: object, **kwargs: object) -> vl_judge.VLVerdict:
            return verdict_by_b64[image_b64]

        spec = describer.SubjectSpec(
            query="dildo",
            visual_description="Single toy with rounded tip.",
            orientation_rule="Tip at top, base at bottom.",
            search_queries=["dildo white background"],
            used_model="qwen3:1.7b",
            unloaded=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            target = out_root / "dildo"
            target.mkdir(parents=True)
            old_bad = target / "001_oldbad.png"
            old_bad.write_bytes(img_existing_bad_text)

            buf = StringIO()
            with (
                redirect_stdout(buf),
                patch("reference_finder.cli.iter_search_images", return_value=iter(candidates)),
                patch(
                    "reference_finder.cli.httpx.Client",
                    return_value=httpx.Client(transport=httpx.MockTransport(dl_handler)),
                ),
                patch("reference_finder.cli.LocalVLJudge.resolve_model", return_value="qwen3-vl-abliterated"),
                patch("reference_finder.cli.LocalVLJudge.unload", return_value=True) as unload_mock,
                patch("reference_finder.cli.generate_subject_spec", return_value=spec),
                patch("reference_finder.cli.LocalVLJudge.evaluate", side_effect=fake_evaluate),
            ):
                rc = cli.main(
                    ["dildo", "-n", "2", "-o", str(out_root), "--workers", "2", "--clean-existing", "--save-report"]
                )

            output = buf.getvalue()
            self.assertEqual(rc, 0)
            unload_mock.assert_called_once()
            self.assertIn("Unloaded qwen3-vl-abliterated from Ollama VRAM.", output)
            self.assertFalse(old_bad.exists())
            saved_pngs = sorted(p.name for p in target.glob("*.png"))
            self.assertEqual(len(saved_pngs), 2)
            self.assertTrue((target / "_report.json").exists())
            # Default output stays concise: no SKIP/REJECT/CLEAN noise, only saved items & summary.
            self.assertIn("Saved (1/2)", output)
            self.assertIn("Saved (2/2)", output)
            self.assertNotIn("SKIP", output)
            self.assertNotIn("REJECT", output)
            self.assertNotIn("CLEAN", output)

            # Verbose mode (-n 3 with 2 good, 1 bad, 1 missing so all 4 candidates are processed).
            verbose_target = out_root / "dildo_v"
            verbose_target.mkdir(parents=True)
            (verbose_target / "001_oldbad.png").write_bytes(img_existing_bad_text)
            buf_v = StringIO()
            with (
                redirect_stdout(buf_v),
                patch("reference_finder.cli.iter_search_images", return_value=iter(candidates)),
                patch(
                    "reference_finder.cli.httpx.Client",
                    return_value=httpx.Client(transport=httpx.MockTransport(dl_handler)),
                ),
                patch("reference_finder.cli.LocalVLJudge.resolve_model", return_value="qwen3-vl-abliterated"),
                patch("reference_finder.cli.LocalVLJudge.unload", return_value=True) as unload_keep_mock,
                patch("reference_finder.cli.generate_subject_spec", return_value=spec),
                patch("reference_finder.cli.LocalVLJudge.evaluate", side_effect=fake_evaluate),
            ):
                rc_v = cli.main(
                    [
                        "dildo",
                        "-n",
                        "3",
                        "-o",
                        str(out_root),
                        "--folder",
                        "dildo_v",
                        "--workers",
                        "2",
                        "--keep-loaded",
                        "--clean-existing",
                        "--verbose",
                    ]
                )
            output_v = buf_v.getvalue()
            self.assertEqual(rc_v, 0)
            unload_keep_mock.assert_not_called()
            self.assertIn("1 skipped, 1 rejected", output_v)
            self.assertIn("CLEAN", output_v)
            self.assertIn("SKIP", output_v)
            self.assertIn("REJECT", output_v)


class LLMUtilsTests(unittest.TestCase):
    def test_ensure_model_available_auto_pull_and_no_pull(self) -> None:
        pull_requests: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "existing:latest"}]})
            if request.url.path == "/api/pull":
                pull_requests.append(json.loads(request.content.decode("utf-8")))
                stream_body = "\n".join(
                    [
                        json.dumps({"status": "downloading", "completed": 50, "total": 100}),
                        json.dumps({"status": "success"}),
                    ]
                )
                return httpx.Response(200, text=stream_body)
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))

        # Already installed (with :latest normalization) -> no pull.
        llm_utils.ensure_model_available(client, "http://localhost:11434/v1", "existing", auto_pull=False)
        self.assertEqual(pull_requests, [])

        # Missing with auto_pull=False -> raises LLMConnectionError.
        with self.assertRaises(llm_utils.LLMConnectionError):
            llm_utils.ensure_model_available(
                client, "http://localhost:11434/v1", llm_utils.DEFAULT_VL_MODEL, auto_pull=False
            )

        # Missing with auto_pull=True -> triggers POST /api/pull.
        llm_utils.ensure_model_available(
            client, "http://localhost:11434/v1", llm_utils.DEFAULT_VL_MODEL, auto_pull=True
        )
        self.assertEqual(
            pull_requests,
            [{"model": llm_utils.DEFAULT_VL_MODEL, "stream": True}],
        )

    def test_ensure_ollama_running_auto_starts_and_respects_flags(self) -> None:
        self.assertTrue(llm_utils.is_local_ollama_url("http://localhost:11434/v1"))
        self.assertTrue(llm_utils.is_local_ollama_url("http://127.0.0.1:11434/v1"))
        self.assertFalse(llm_utils.is_local_ollama_url("http://localhost:8080/v1"))
        self.assertFalse(llm_utils.is_local_ollama_url("http://192.168.1.50:11434/v1"))

        # 1. Non-Ollama URL -> no probe, no spawn.
        non_ollama_client = httpx.Client(
            transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(AssertionError("should not probe")))
        )
        self.assertFalse(llm_utils.ensure_ollama_running(non_ollama_client, "http://localhost:8080/v1"))

        # 2. Already running -> returns False without spawning.
        running_client = httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"models": []}))
        )
        with patch("reference_finder.llm_utils.subprocess.Popen") as popen_mock:
            self.assertFalse(llm_utils.ensure_ollama_running(running_client, "http://localhost:11434/v1"))
            popen_mock.assert_not_called()

        # 3. Down with auto_start=False -> raises without spawning.
        def always_down(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=req)

        down_client = httpx.Client(transport=httpx.MockTransport(always_down))
        with patch("reference_finder.llm_utils.subprocess.Popen") as popen_mock:
            with self.assertRaises(llm_utils.LLMConnectionError):
                llm_utils.ensure_ollama_running(down_client, "http://localhost:11434/v1", auto_start=False)
            popen_mock.assert_not_called()

        # 4. Down with no ollama binary -> raises helpful error.
        with patch("reference_finder.llm_utils.shutil.which", return_value=None):
            with self.assertRaises(llm_utils.LLMConnectionError):
                llm_utils.ensure_ollama_running(down_client, "http://localhost:11434/v1", auto_start=True)

        # 5. Down, then becomes ready after spawning `ollama serve`.
        attempts = {"count": 0}

        def starts_on_second_call(req: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise httpx.ConnectError("connection refused", request=req)
            return httpx.Response(200, json={"models": []})

        starting_client = httpx.Client(transport=httpx.MockTransport(starts_on_second_call))

        class FakeProc:
            returncode = None

            def poll(self) -> int | None:
                return None

        with (
            patch("reference_finder.llm_utils.shutil.which", return_value="/usr/local/bin/ollama"),
            patch("reference_finder.llm_utils.subprocess.Popen", return_value=FakeProc()) as popen_mock,
        ):
            started = llm_utils.ensure_ollama_running(
                starting_client,
                "http://localhost:11434/v1",
                auto_start=True,
                startup_timeout=2.0,
                poll_interval=0.01,
            )
            self.assertTrue(started)
            popen_mock.assert_called_once()
            cmd = popen_mock.call_args.args[0]
            self.assertEqual(cmd, ["/usr/local/bin/ollama", "serve"])
            self.assertTrue(popen_mock.call_args.kwargs.get("start_new_session"))

    def test_vram_detection_and_worker_recommendation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp)
            # Small iGPU (512 MiB) + discrete 24 GiB GPU -> should pick the discrete GPU.
            igpu = drm / "card0" / "device"
            igpu.mkdir(parents=True)
            (igpu / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
            (igpu / "mem_info_vram_used").write_text(str(128 * 1024 * 1024), encoding="utf-8")

            dgpu = drm / "card1" / "device"
            dgpu.mkdir(parents=True)
            (dgpu / "mem_info_vram_total").write_text(str(24576 * 1024 * 1024), encoding="utf-8")
            (dgpu / "mem_info_vram_used").write_text(str(15360 * 1024 * 1024), encoding="utf-8")

            info = llm_utils.detect_gpu_vram(drm_root=drm)
            assert info is not None
            self.assertEqual(info.total_mb, 24576)
            self.assertEqual(info.used_mb, 15360)
            self.assertEqual(info.free_mb, 9216)

        # Remote / unknown GPU -> safe fallback to 1 worker.
        self.assertEqual(llm_utils.recommend_vlm_workers(None), 1)
        self.assertEqual(
            llm_utils.recommend_vlm_workers(llm_utils.VRAMInfo(24576, 8000, 16576, "test"), is_local=False),
            1,
        )
        # 8 GiB GPU with 3 GiB free -> 1 worker.
        self.assertEqual(
            llm_utils.recommend_vlm_workers(llm_utils.VRAMInfo(8192, 5120, 3072, "test")),
            1,
        )
        # 12 GiB GPU with 6 GiB free (4 GiB headroom -> 2 GiB usable) -> 1 worker.
        self.assertEqual(
            llm_utils.recommend_vlm_workers(llm_utils.VRAMInfo(12288, 6144, 6144, "test")),
            1,
        )
        # 24 GiB GPU with 9 GiB free (6 GiB headroom -> 3 GiB usable) -> 2 workers.
        self.assertEqual(
            llm_utils.recommend_vlm_workers(llm_utils.VRAMInfo(24576, 15360, 9216, "test")),
            2,
        )
        # 24 GiB GPU with 16 GiB free -> capped at 3 workers to preserve system responsiveness.
        self.assertEqual(
            llm_utils.recommend_vlm_workers(llm_utils.VRAMInfo(24576, 8192, 16384, "test")),
            3,
        )


class BanlistTests(unittest.TestCase):
    def test_parse_ban_indices_formats(self) -> None:
        self.assertEqual(banlist.parse_ban_indices(["12,", "15,", "17"]), [12, 15, 17])
        self.assertEqual(banlist.parse_ban_indices(["12,15,17"]), [12, 15, 17])
        self.assertEqual(banlist.parse_ban_indices(["12", "15", "12", "17"]), [12, 15, 17])
        with self.assertRaises(ValueError):
            banlist.parse_ban_indices(["0"])
        with self.assertRaises(ValueError):
            banlist.parse_ban_indices(["abc"])

    def test_cli_ban_syntax_deletes_images_and_skips_in_future_runs(self) -> None:
        img_a = make_png_bytes(500, 500, pattern=0)
        img_b = make_png_bytes(500, 500, pattern=1)
        img_c = make_png_bytes(500, 500, pattern=2)
        # Re-encoded copy of img_a (different bytes / SHA-256, identical perceptual dHash).
        with Image.open(BytesIO(img_a)) as im:
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=92)
            img_a_reencoded = buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            folder = out_root / "facial"
            folder.mkdir(parents=True)
            (folder / "001_aaaa1111.png").write_bytes(img_a)
            (folder / "002_bbbb2222.png").write_bytes(img_b)
            (folder / "003_cccc3333.png").write_bytes(img_c)

            out_buf = StringIO()
            with redirect_stdout(out_buf):
                rc = cli.main(["-ban", "facial", "1,", "3", "-o", str(out_root)])
            self.assertEqual(rc, 0)
            self.assertFalse((folder / "001_aaaa1111.png").exists())
            self.assertTrue((folder / "002_bbbb2222.png").exists())
            self.assertFalse((folder / "003_cccc3333.png").exists())

            entries = banlist.load_banned_entries(folder)
            self.assertEqual(len(entries), 2)
            self.assertEqual({e["file"] for e in entries}, {"001_aaaa1111.png", "003_cccc3333.png"})

            # Also verify query-first syntax: "facial" -ban 2
            out_buf2 = StringIO()
            with redirect_stdout(out_buf2):
                rc2 = cli.main(["facial", "-ban", "2", "-o", str(out_root)])
            self.assertEqual(rc2, 0)
            self.assertFalse((folder / "002_bbbb2222.png").exists())
            self.assertEqual(len(banlist.load_banned_entries(folder)), 3)

            # Future run must skip exact AND near-duplicate (re-encoded) banned images before VLM.
            img_fresh = make_png_bytes(500, 500, pattern=3)

            def dl_handler(request: httpx.Request) -> httpx.Response:
                mapping = {
                    "/banned_exact.png": img_a,
                    "/banned_reencoded.jpg": img_a_reencoded,
                    "/fresh.png": img_fresh,
                }
                content = mapping.get(request.url.path)
                if content is None:
                    return httpx.Response(404)
                ctype = "image/jpeg" if request.url.path.endswith(".jpg") else "image/png"
                return httpx.Response(200, headers={"content-type": ctype}, content=content)

            candidates = [
                search.ImageCandidate(url="https://example.com/banned_exact.png"),
                search.ImageCandidate(url="https://example.com/banned_reencoded.jpg"),
                search.ImageCandidate(url="https://example.com/fresh.png"),
            ]
            spec = describer.fallback_subject_spec("facial", allow_people=True)
            verdict_ok = vl_judge.VLVerdict(True, True, False, True, True, True, True, 9, "fresh ok")

            run_buf = StringIO()
            with (
                redirect_stdout(run_buf),
                patch("reference_finder.cli.iter_search_images", return_value=iter(candidates)),
                patch(
                    "reference_finder.cli.httpx.Client",
                    return_value=httpx.Client(transport=httpx.MockTransport(dl_handler)),
                ),
                patch("reference_finder.cli.LocalVLJudge.resolve_model", return_value="qwen3-vl-abliterated"),
                patch("reference_finder.cli.LocalVLJudge.unload", return_value=True),
                patch("reference_finder.cli.generate_subject_spec", return_value=spec),
                patch("reference_finder.cli.LocalVLJudge.evaluate", return_value=verdict_ok) as eval_mock,
            ):
                rc_run = cli.main(["facial", "-n", "1", "-o", str(out_root), "--workers", "1", "-v"])

            self.assertEqual(rc_run, 0)
            # Only the 1 fresh image should reach the VLM judge; both banned variants are skipped pre-VLM.
            self.assertEqual(eval_mock.call_count, 1)
            self.assertIn("banned image", run_buf.getvalue())
            saved_imgs = [p for p in folder.iterdir() if p.suffix.lower() in banlist.IMAGE_EXTENSIONS]
            self.assertEqual(len(saved_imgs), 1)


class GUITests(unittest.TestCase):
    def test_gui_state_and_http_endpoints(self) -> None:
        img_1 = make_png_bytes(500, 500, pattern=0)
        img_2 = make_png_bytes(500, 500, pattern=1)

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            folder = out_root / "dildo"
            folder.mkdir(parents=True)
            (folder / "001_first.png").write_bytes(img_1)
            (folder / "002_second.png").write_bytes(img_2)
            (folder / "_report.json").write_text(
                json.dumps([{"status": "kept", "file": "001_first.png", "score": 9, "reason": "clean"}]),
                encoding="utf-8",
            )

            # Path traversal and non-image deletion must be rejected.
            state = gui.GUIState(out_dir=out_root)
            self.assertIsNone(gui._safe_child(out_root, "..", "etc"))
            self.assertIsNone(state.ban_image("dildo", "_report.json"))
            self.assertIsNone(state.delete_image("dildo", "_report.json"))

            fake_vram = llm_utils.VRAMInfo(24576, 8192, 16384, "mock")
            with (
                patch("reference_finder.gui.detect_gpu_vram", return_value=fake_vram),
                patch("reference_finder.gui._query_ollama_ps", return_value=(True, ["qwen3-vl:8b"])),
            ):
                status = state.get_status()
                self.assertEqual(status["vram"]["total_mb"], 24576)
                self.assertEqual(status["recommended_workers"], 3)
                self.assertTrue(status["ollama_running"])
                self.assertEqual(status["loaded_models"], ["qwen3-vl:8b"])

            # Spin up the real stdlib HTTP server on an ephemeral loopback port.
            server, srv_state = gui.create_gui_server(out_dir=out_root, port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with (
                    patch("reference_finder.gui.detect_gpu_vram", return_value=fake_vram),
                    patch("reference_finder.gui._query_ollama_ps", return_value=(True, ["qwen3-vl:8b"])),
                    httpx.Client(timeout=5.0) as client,
                ):
                    r_home = client.get(f"{base}/")
                    self.assertEqual(r_home.status_code, 200)
                    self.assertIn("ReferenceFinder", r_home.text)
                    self.assertIn("lb-prev", r_home.text)
                    self.assertIn("lb-next", r_home.text)
                    self.assertIn("ArrowLeft", r_home.text)
                    self.assertIn("ArrowRight", r_home.text)
                    self.assertIn("e.key === 'd'", r_home.text)
                    self.assertIn("deleteImage(lightboxFile)", r_home.text)
                    self.assertIn("lb-star", r_home.text)
                    self.assertIn("lb-hotkeys", r_home.text)
                    self.assertIn("e.key === 'f'", r_home.text)
                    self.assertIn("toggleFavorite", r_home.text)
                    self.assertIn("e.key === 'b'", r_home.text)
                    self.assertIn("banImage(lightboxFile)", r_home.text)
                    self.assertIn("nsfw-real-check", r_home.text)
                    self.assertIn("nsfw-art-check", r_home.text)

                    r_status = client.get(f"{base}/api/status")
                    self.assertEqual(r_status.status_code, 200)
                    self.assertEqual(r_status.json()["vram"]["free_mb"], 16384)

                    r_folders = client.get(f"{base}/api/folders")
                    self.assertEqual(r_folders.status_code, 200)
                    self.assertEqual(r_folders.json()["folders"][0]["name"], "dildo")
                    self.assertEqual(r_folders.json()["folders"][0]["image_count"], 2)

                    r_imgs = client.get(f"{base}/api/folders/dildo/images")
                    self.assertEqual(r_imgs.status_code, 200)
                    imgs_payload = r_imgs.json()["images"]
                    self.assertEqual(len(imgs_payload), 2)
                    self.assertEqual(imgs_payload[0]["score"], 9)

                    r_file = client.get(f"{base}/images/dildo/001_first.png")
                    self.assertEqual(r_file.status_code, 200)
                    self.assertEqual(r_file.content, img_1)

                    r_trav = client.get(f"{base}/images/dildo/_report.json")
                    self.assertEqual(r_trav.status_code, 404)

                    r_ban = client.post(
                        f"{base}/api/folders/dildo/ban",
                        json={"filename": "001_first.png"},
                    )
                    self.assertEqual(r_ban.status_code, 200)
                    self.assertEqual(r_ban.json()["banned_count"], 1)
                    self.assertEqual(r_ban.json()["remaining"], 1)
                    self.assertFalse((folder / "001_first.png").exists())

                    r_del = client.post(
                        f"{base}/api/folders/dildo/delete",
                        json={"filename": "002_second.png"},
                    )
                    self.assertEqual(r_del.status_code, 200)
                    self.assertEqual(r_del.json()["remaining"], 0)
                    self.assertFalse((folder / "002_second.png").exists())

                    r_clear = client.post(f"{base}/api/folders/dildo/clear-bans")
                    self.assertEqual(r_clear.status_code, 200)
                    self.assertEqual(r_clear.json()["cleared"], 1)
                    self.assertEqual(banlist.load_banned_entries(folder), [])
            finally:
                srv_state.stop_run()
                server.shutdown()
                server.server_close()


class NSFWSearchBackendTests(unittest.TestCase):
    def test_resolve_backends_combinations(self) -> None:
        self.assertEqual(
            search.resolve_backends(nsfw_real=False, nsfw_illustrated=False),
            ("duckduckgo", "bing", "openverse", "wikimedia"),
        )
        self.assertEqual(
            search.resolve_backends(nsfw_real=True, nsfw_illustrated=False),
            ("pornpics", "redgifs", "erome", "xhamster", "duckduckgo"),
        )
        self.assertEqual(
            search.resolve_backends(nsfw_real=False, nsfw_illustrated=True),
            ("danbooru", "e621", "yandere", "duckduckgo"),
        )
        self.assertEqual(
            search.resolve_backends(nsfw_real=True, nsfw_illustrated=True),
            ("pornpics", "redgifs", "erome", "xhamster", "danbooru", "e621", "yandere", "duckduckgo"),
        )

    def test_cli_nsfw_flags(self) -> None:
        args_default = cli.build_parser().parse_args(["bukkake"])
        self.assertFalse(args_default.nsfw)
        self.assertFalse(args_default.nsfw_art)

        args_both = cli.build_parser().parse_args(["bukkake", "--nsfw", "--nsfw-art"])
        self.assertTrue(args_both.nsfw)
        self.assertTrue(args_both.nsfw_art)

    def test_nsfw_http_backends_offline(self) -> None:
        token_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal token_calls
            host = request.url.host
            path = request.url.path

            if host == "www.pornpics.com" and path == "/search/srch.php":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "g_url": "https://www.pornpics.com/galleries/sample-1/",
                            "t_url": "https://cdni.pornpics.com/300/1/2/3/img1.jpg",
                            "t_url_460": "https://cdni.pornpics.com/460/1/2/3/img1.jpg",
                            "desc": "Sample gallery 1",
                        }
                    ],
                )

            if host == "api.redgifs.com" and path == "/v2/auth/temporary":
                token_calls += 1
                return httpx.Response(200, json={"token": f"tok-{token_calls}"})

            if host == "api.redgifs.com" and path == "/v2/gifs/search":
                auth = request.headers.get("authorization", "")
                if auth != "Bearer tok-1":
                    return httpx.Response(401, json={"error": "bad token"})
                return httpx.Response(
                    200,
                    json={
                        "gifs": [
                            {
                                "id": "abc123",
                                "width": 1080,
                                "height": 1920,
                                "tags": ["TagA", "TagB"],
                                "urls": {
                                    "hd": "https://media.redgifs.com/Abc123-large.jpg",
                                    "thumbnail": "https://media.redgifs.com/Abc123-small.jpg",
                                    "html": "https://www.redgifs.com/ifr/abc123",
                                },
                            }
                        ]
                    },
                )

            if host == "www.erome.com" and path == "/search":
                return httpx.Response(
                    200,
                    text='<a href="https://www.erome.com/a/Alb123">Album</a>',
                )

            if host == "www.erome.com" and path == "/a/Alb123":
                return httpx.Response(
                    200,
                    text=(
                        '<img width="1200" height="900" alt="Erome Photo" '
                        'class="img-front" data-src="https://s97.erome.com/1/Alb123/pic1.jpg" >'
                    ),
                )

            if host == "xhamster.com" and path.startswith("/search/"):
                payload = json.dumps(
                    {
                        "searchResult": {
                            "videoThumbProps": [
                                {
                                    "title": "XH Sample",
                                    "pageURL": "https://xhamster.com/videos/sample-1",
                                    "thumbURL": "https://ic-vt-nss.xhcdn.com/small.jpg",
                                    "imageURL": "https://ic-vt-nss.xhcdn.com/1280x720.jpg",
                                }
                            ]
                        }
                    }
                )
                return httpx.Response(
                    200,
                    text=f"<script>window.initials={payload};</script>",
                )

            if host == "e621.net" and path == "/posts.json":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": 42,
                            "files": {
                                "meta": {"ext": "png", "size": 500_000},
                                "original": {
                                    "width": 1600,
                                    "height": 1200,
                                    "url": "https://static1.e621.net/data/ab/cd/42.png",
                                },
                                "preview": {
                                    "jpg": "https://static1.e621.net/data/preview/ab/cd/42.jpg",
                                },
                            },
                        },
                        {
                            "id": 43,
                            "files": {
                                "meta": {"ext": "webm", "size": 900_000},
                                "original": {
                                    "width": 1280,
                                    "height": 720,
                                    "url": "https://static1.e621.net/data/ab/cd/43.webm",
                                },
                            },
                        },
                    ],
                )

            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(handler)) as mock_http:
            stream = search.iter_search_images(
                "bukkake",
                backends=("pornpics", "redgifs", "erome", "xhamster", "e621"),
                max_pages_per_query=1,
                http_client=mock_http,
            )
            results = list(stream)

        by_backend = {c.backend: c for c in results}
        self.assertEqual(
            set(by_backend.keys()),
            {"pornpics", "redgifs", "erome", "xhamster", "e621"},
        )
        self.assertEqual(by_backend["pornpics"].url, "https://cdni.pornpics.com/1280/1/2/3/img1.jpg")
        self.assertEqual(by_backend["redgifs"].url, "https://media.redgifs.com/Abc123-large.jpg")
        self.assertEqual(token_calls, 1)
        self.assertEqual(by_backend["erome"].url, "https://s97.erome.com/1/Alb123/pic1.jpg")
        self.assertEqual(by_backend["erome"].width, 1200)
        self.assertEqual(by_backend["xhamster"].url, "https://ic-vt-nss.xhcdn.com/1280x720.jpg")
        self.assertEqual(by_backend["e621"].url, "https://static1.e621.net/data/ab/cd/42.png")
        # Ensure .webm post from e621 was filtered out.
        self.assertEqual(len(results), 5)


class FavoritesTests(unittest.TestCase):
    def test_toggle_remove_and_focus_hints(self) -> None:
        from reference_finder import favorites

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "mug"
            folder.mkdir()
            (folder / "001.jpg").write_bytes(b"img1")
            (folder / "002.jpg").write_bytes(b"img2")

            starred, entries = favorites.toggle_favorite(
                folder,
                "001.jpg",
                meta={"reason": "crisp ceramic mug on white", "depicted_item": "ceramic mug"},
            )
            self.assertTrue(starred)
            self.assertEqual(len(entries), 1)
            self.assertEqual(favorites.load_favorite_filenames(folder), {"001.jpg"})

            hints = favorites.build_favorite_focus_hints(folder)
            self.assertIn("001.jpg", hints)
            self.assertIn("crisp ceramic mug on white", hints)

            desc_prompt = describer.build_describer_prompt("coffee mug", favorite_hints=hints)
            self.assertIn("STARRED 'GREAT' EXAMPLES", desc_prompt)
            self.assertIn("crisp ceramic mug on white", desc_prompt)

            spec = describer.SubjectSpec(
                query="coffee mug",
                visual_description="A ceramic coffee mug.",
                favorite_hints=hints,
            )
            judge_prompt = vl_judge.build_judge_prompt("coffee mug", subject_spec=spec)
            self.assertIn("PREFERRED / STARRED EXAMPLES", judge_prompt)
            self.assertIn("crisp ceramic mug on white", judge_prompt)

            # Toggle off
            starred2, entries2 = favorites.toggle_favorite(folder, "001.jpg")
            self.assertFalse(starred2)
            self.assertEqual(entries2, [])

            # Toggle on then remove
            favorites.toggle_favorite(folder, "002.jpg")
            self.assertTrue(favorites.remove_favorite(folder, "002.jpg"))
            self.assertEqual(favorites.load_favorite_filenames(folder), set())

    def test_gui_favorite_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            folder = out_root / "apple"
            folder.mkdir()
            (folder / "001.jpg").write_bytes(b"fakejpg")

            server, _state = gui.create_gui_server(out_dir=out_root, port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with httpx.Client(timeout=5.0) as client:
                    r1 = client.post(f"{base}/api/folders/apple/favorite", json={"filename": "001.jpg"})
                    self.assertEqual(r1.status_code, 200)
                    self.assertTrue(r1.json()["starred"])
                    self.assertEqual(r1.json()["starred_count"], 1)

                    r_imgs = client.get(f"{base}/api/folders/apple/images")
                    self.assertEqual(r_imgs.status_code, 200)
                    self.assertEqual(r_imgs.json()["starred_count"], 1)
                    self.assertTrue(r_imgs.json()["images"][0]["starred"])

                    r2 = client.post(f"{base}/api/folders/apple/favorite", json={"filename": "001.jpg"})
                    self.assertEqual(r2.status_code, 200)
                    self.assertFalse(r2.json()["starred"])
                    self.assertEqual(r2.json()["starred_count"], 0)
            finally:
                server.shutdown()
                server.server_close()


    def test_e621_tag_normalization_and_fallback(self) -> None:
        from reference_finder.search import _normalize_e621_tags, _search_e621

        self.assertEqual(_normalize_e621_tags("furry woman portrait photo"), ["anthro", "female"])
        self.assertEqual(_normalize_e621_tags("trans-woman furry hd"), ["gynomorph", "anthro"])

        seen_tags: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            tags = request.url.params.get("tags", "")
            seen_tags.append(tags)
            if tags == "anthro female":
                return httpx.Response(200, json={"posts": []})
            if tags == "anthro -comic":
                return httpx.Response(
                    200,
                    json={
                        "posts": [
                            {
                                "id": 99,
                                "file": {
                                    "ext": "png",
                                    "size": 12345,
                                    "width": 800,
                                    "height": 800,
                                    "url": "https://static1.e621.net/data/11/22/99.png",
                                },
                                "preview": {"url": "https://static1.e621.net/data/preview/11/22/99.jpg"},
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"posts": []})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        results = _search_e621(client, "furry female photo", page=1)
        self.assertEqual(seen_tags, ["anthro female -comic", "anthro -comic"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["image"], "https://static1.e621.net/data/11/22/99.png")

    def test_art_mode_describer_and_vl_prompt(self) -> None:
        from reference_finder.describer import fallback_subject_spec
        from reference_finder.vl_judge import build_judge_prompt

        spec = fallback_subject_spec(
            "furry",
            gender="female",
            subject_type="person_or_scene",
            art_mode=True,
        )
        self.assertTrue(spec.art_mode)
        self.assertTrue(all("photo" not in q and "real" not in q for q in spec.search_queries))
        prompt = build_judge_prompt("furry", subject_spec=spec)
        self.assertIn("Illustrated, drawn, anime, or digital artwork is EXPECTED", prompt)
        self.assertIn("set text=false by default in artwork", prompt)
        self.assertIn("normal illustrated backgrounds", prompt)
        self.assertIn("normal artistic sparkles", prompt)

    def test_danbooru_and_yandere_backends_offline(self) -> None:
        from reference_finder.search import _search_danbooru, _search_yandere

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            tags = request.url.params.get("tags", "")
            if host == "danbooru.donmai.us":
                if tags == "furry 1girl":
                    return httpx.Response(
                        200,
                        json=[
                            {
                                "id": 101,
                                "file_ext": "jpg",
                                "file_size": 100000,
                                "file_url": "https://cdn.donmai.us/original/101.jpg",
                                "preview_file_url": "https://cdn.donmai.us/preview/101.jpg",
                                "image_width": 800,
                                "image_height": 1000,
                            },
                            {
                                "id": 102,
                                "file_ext": "webm",
                                "file_url": "https://cdn.donmai.us/original/102.webm",
                            },
                        ],
                    )
                return httpx.Response(200, json=[])
            if host == "yande.re":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": 201,
                            "file_ext": "png",
                            "file_size": 200000,
                            "file_url": "https://files.yande.re/image/201.png",
                            "preview_url": "https://assets.yande.re/preview/201.jpg",
                            "width": 1200,
                            "height": 900,
                        }
                    ],
                )
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        dan = _search_danbooru(client, "furry female photo", page=1)
        self.assertEqual(len(dan), 1)
        self.assertEqual(dan[0]["image"], "https://cdn.donmai.us/original/101.jpg")

        yan = _search_yandere(client, "furry female", page=1)
        self.assertEqual(len(yan), 1)
        self.assertEqual(yan[0]["image"], "https://files.yande.re/image/201.png")

    def test_gui_rejected_import_and_clear_folder(self) -> None:
        from reference_finder.gui import GUIState, _make_handler
        from http.server import ThreadingHTTPServer
        import io
        import threading

        def _img_bytes(color: tuple[int, int, int]) -> bytes:
            buf = io.BytesIO()
            Image.new("RGB", (420, 420), color=color).save(buf, format="JPEG")
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            folder = out_dir / "apple"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "001.jpg").write_bytes(_img_bytes((40, 40, 40)))
            (folder / "_banned.json").write_text("[]", encoding="utf-8")
            (folder / "_favorites.json").write_text('[{"file": "001.jpg"}]', encoding="utf-8")

            rej_dir = folder / "_rejected"
            rej_dir.mkdir(parents=True, exist_ok=True)
            (rej_dir / "rej_abc.jpg").write_bytes(_img_bytes((90, 90, 90)))
            (rej_dir / "_meta.json").write_text(
                json.dumps({"rej_abc.jpg": {"flags": "text", "score": 4, "reason": "has watermark"}}),
                encoding="utf-8",
            )

            state = GUIState(out_dir=out_dir)
            server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with httpx.Client(timeout=5.0) as client:
                    r_imgs = client.get(f"{base}/api/folders/apple/images")
                    self.assertEqual(r_imgs.status_code, 200)
                    self.assertEqual(r_imgs.json()["rejected_count"], 1)

                    r_rej = client.get(f"{base}/api/folders/apple/rejected")
                    self.assertEqual(r_rej.status_code, 200)
                    self.assertEqual(len(r_rej.json()["images"]), 1)
                    self.assertEqual(r_rej.json()["images"][0]["flags"], "text")

                    r_raw = client.get(f"{base}/rejected/apple/rej_abc.jpg")
                    self.assertEqual(r_raw.status_code, 200)

                    r_imp = client.post(
                        f"{base}/api/folders/apple/rejected/import",
                        json={"filename": "rej_abc.jpg"},
                    )
                    self.assertEqual(r_imp.status_code, 200)
                    self.assertEqual(r_imp.json()["imported"], "002.jpg")
                    self.assertEqual(r_imp.json()["results_count"], 2)
                    self.assertEqual(r_imp.json()["rejected_count"], 0)
                    self.assertTrue((folder / "002.jpg").is_file())
                    self.assertFalse((rej_dir / "rej_abc.jpg").exists())

                    r_clr = client.post(f"{base}/api/folders/apple/clear")
                    self.assertEqual(r_clr.status_code, 200)
                    self.assertEqual(r_clr.json()["deleted"], 2)
                    self.assertFalse((folder / "001.jpg").is_file())
                    self.assertFalse((folder / "002.jpg").is_file())
                    self.assertFalse((folder / "_favorites.json").exists())
                    self.assertTrue((folder / "_banned.json").is_file())

                    r_clr_rej = client.post(f"{base}/api/folders/apple/rejected/clear")
                    self.assertEqual(r_clr_rej.status_code, 200)
                    self.assertEqual(r_clr_rej.json()["rejected_count"], 0)
            finally:
                server.shutdown()
                server.server_close()


class MonochromeAndLenientTextTests(unittest.TestCase):
    def test_wants_monochrome_detection(self) -> None:
        self.assertFalse(downloader.wants_monochrome("furry"))
        self.assertFalse(downloader.wants_monochrome("coffee mug"))
        self.assertTrue(downloader.wants_monochrome("black and white portrait"))
        self.assertTrue(downloader.wants_monochrome("b&w photo"))
        self.assertTrue(downloader.wants_monochrome("grayscale sketch"))
        self.assertTrue(downloader.wants_monochrome("portrait", description="monochrome style"))

    def test_validate_and_prepare_image_rejects_and_allows_grayscale(self) -> None:
        l_buf = BytesIO()
        Image.new("L", (450, 450), color=128).save(l_buf, format="PNG")
        prep_l, reason_l = downloader.validate_and_prepare_image(
            "https://x/gray_l.png", l_buf.getvalue(), min_size=400
        )
        self.assertIsNone(prep_l)
        self.assertEqual(reason_l, "black and white / grayscale")

        gray_rgb = make_png_bytes(450, 450, color=(128, 128, 128), mode="RGB")
        prep_rgb, reason_rgb = downloader.validate_and_prepare_image("https://x/gray_rgb.png", gray_rgb, min_size=400)
        self.assertIsNone(prep_rgb)
        self.assertEqual(reason_rgb, "black and white / grayscale")

        prep_ok, reason_ok = downloader.validate_and_prepare_image(
            "https://x/gray_ok.png", gray_rgb, min_size=400, allow_grayscale=True
        )
        self.assertIsNone(reason_ok)
        self.assertIsNotNone(prep_ok)

        # Small colored object (~5% area) on a white background should still pass
        img = Image.new("RGB", (400, 400), color=(255, 255, 255))
        for x in range(150, 240):
            for y in range(150, 240):
                img.putpixel((x, y), (220, 40, 40))
        buf = BytesIO()
        img.save(buf, format="PNG")
        prep_small_color, reason_small_color = downloader.validate_and_prepare_image(
            "https://x/small_color.png", buf.getvalue(), min_size=400
        )
        self.assertIsNone(reason_small_color)
        self.assertIsNotNone(prep_small_color)

    def test_build_judge_prompt_monochrome_and_art_text_lenience(self) -> None:
        spec_color = describer.SubjectSpec(
            query="furry",
            visual_description="Furry character",
            subject_type="person_or_scene",
            allow_people=True,
            art_mode=True,
            allow_grayscale=False,
        )
        prompt_color = vl_judge.build_judge_prompt("furry", subject_spec=spec_color)
        self.assertIn("black-and-white, grayscale, or monochrome", prompt_color)
        self.assertIn("set text=false by default in artwork", prompt_color)
        self.assertIn("comic/comic strip", prompt_color)
        self.assertIn("speech bubbles or comic dialogue", prompt_color)

        spec_mono = describer.SubjectSpec(
            query="black and white sketch",
            visual_description="Sketch",
            subject_type="person_or_scene",
            allow_people=True,
            art_mode=True,
            allow_grayscale=True,
        )
        prompt_mono = vl_judge.build_judge_prompt("black and white sketch", subject_spec=spec_mono)
        self.assertNotIn("black-and-white, grayscale, or monochrome", prompt_mono)

    def test_comic_filtering_helpers(self) -> None:
        self.assertFalse(search._wants_comic("furry"))
        self.assertTrue(search._wants_comic("furry comic"))
        self.assertTrue(search._is_comic_post({"tags": {"meta": ["comic"]}}))
        self.assertTrue(search._is_comic_post({"tag_string": "1girl comic"}))
        self.assertTrue(search._is_comic_post({"tags": "anthro 4koma"}))
        self.assertFalse(search._is_comic_post({"tag_string": "1girl solo"}))

    def test_franchise_disambiguation_and_literal_query_prepend(self) -> None:
        desc_prompt = describer.build_describer_prompt(
            "rule34 misty",
            user_description="pokemon",
            art_mode=True,
        )
        self.assertIn("franchise, series, or context disambiguator", desc_prompt)
        self.assertIn("Do NOT guess or invent specific outfit colors", desc_prompt)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "huihui_ai/qwen3-vl-abliterated:8b-instruct"}]})
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "subject_type": "person_or_scene",
                                            "visual_description": "Misty from Pokemon.",
                                            "exclude_lookalikes": "",
                                            "require_single_item": True,
                                            "allow_people": True,
                                            "orientation_rule": "Upright",
                                            "search_queries": ["misty pokemon art", "rule34 misty pokemon"],
                                        }
                                    )
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        spec = describer.generate_subject_spec(
            "rule34 misty",
            vl_model="huihui_ai/qwen3-vl-abliterated:8b-instruct",
            description_override="pokemon",
            art_mode=True,
            auto_pull=False,
            auto_start=False,
            client=client,
        )
        self.assertEqual(spec.search_queries[0], "rule34 misty pokemon")
        self.assertEqual(spec.search_queries.count("rule34 misty pokemon"), 1)

        judge_prompt = vl_judge.build_judge_prompt("rule34 misty", subject_spec=spec)
        self.assertIn("franchise/series/context disambiguator", judge_prompt)
        self.assertIn("do NOT require franchise creatures", judge_prompt)

    def test_booru_filler_stripping_and_character_series_attempts(self) -> None:
        tags = search._normalize_booru_tags("rule34 misty pokemon", synonyms={}, max_tags=4)
        self.assertEqual(tags, ["misty", "pokemon"])
        self.assertEqual(
            search._booru_tag_attempts(["misty", "pokemon"], max_tags=2),
            [["misty_(pokemon)"], ["misty", "pokemon"], ["misty"]],
        )
        self.assertEqual(
            search._booru_tag_attempts(["anthro", "female"], max_tags=4),
            [["anthro", "female"], ["anthro"]],
        )

    def test_download_headers_for_booru_cdns(self) -> None:
        danbooru_hdrs = downloader._download_headers_for_url("https://cdn.donmai.us/original/aa/bb/test.jpg")
        self.assertEqual(danbooru_hdrs["Referer"], "https://danbooru.donmai.us/")
        self.assertTrue(danbooru_hdrs["User-Agent"].startswith("ReferenceFinder/"))

        e621_hdrs = downloader._download_headers_for_url("https://static1.e621.net/data/aa/bb/test.png")
        self.assertEqual(e621_hdrs["Referer"], "https://e621.net/")

        generic_hdrs = downloader._download_headers_for_url("https://example.com/test.jpg")
        self.assertEqual(generic_hdrs, downloader.DEFAULT_HEADERS)


if __name__ == "__main__":
    unittest.main()
