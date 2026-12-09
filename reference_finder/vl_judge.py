"""Local Vision-Language Model (OpenAI-compatible) image evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from .describer import DEFAULT_ORIENTATION_RULE, SubjectSpec
from .llm_utils import (
    DEFAULT_VL_MODEL,
    LLMConnectionError,
    auth_headers,
    ensure_model_available,
    ensure_ollama_running,
    extract_json_object,
    extract_message_text,
    is_refusal_response,
    list_ollama_tags,
    list_server_models,
    pick_vision_model,
)


class VLMConnectionError(LLMConnectionError):
    """Raised when the local VLM server cannot be reached or has no models."""


@dataclass(slots=True)
class VLVerdict:
    """Structured result from the VLM reference-image check."""

    accepted: bool
    matches_subject: bool
    has_text: bool
    single_reference: bool
    correct_orientation: bool
    is_clear: bool
    clean_background: bool
    score: int
    reason: str
    refused: bool = False
    raw_text: str = ""


def build_judge_prompt(
    subject: str,
    *,
    subject_spec: SubjectSpec | None = None,
    strict_no_bg: bool = False,
    require_single_item: bool | None = None,
    orientation_rule: str | None = None,
    custom_criteria: str | None = None,
) -> str:
    """Create the strict evaluation prompt for a candidate reference image."""
    spec_desc = (
        subject_spec.visual_description
        if subject_spec and subject_spec.visual_description
        else f"A clear visual reference of {subject!r}."
    )
    single_mode = (
        require_single_item
        if require_single_item is not None
        else (subject_spec.require_single_item if subject_spec else True)
    )
    orient_text = (
        orientation_rule
        or (subject_spec.orientation_rule if subject_spec else DEFAULT_ORIENTATION_RULE)
    )

    single_rule = (
        f"3. single_reference: true ONLY if the image shows ONE single {subject!r} "
        "(reject if 2 or more items/variants are shown side-by-side, in a lineup, or in a collage/grid)."
        if single_mode
        else "3. single_reference: true ONLY if the image is a single unified photograph/frame "
        "(reject multi-panel collages, grids, or split-screen comparisons)."
    )
    bg_rule = (
        "6. clean_background: true ONLY if the subject is isolated on a plain, solid, white, "
        "transparent, or completely uniform backdrop with no distracting objects."
        if strict_no_bg
        else "6. clean_background: true if the background has minimal interference and does not "
        "distract from or obscure the subject (prefer plain, studio, or uncluttered backgrounds)."
    )
    extra = f"\n7. extra_criteria: {custom_criteria}" if custom_criteria else ""

    return (
        f"You are a strict curator building a clean visual reference dataset for: {subject!r}.\n"
        f"Expected visual appearance: {spec_desc}\n\n"
        "Inspect the attached image carefully and answer EVERY criterion objectively:\n"
        f"1. matches_subject: true ONLY if the image clearly depicts {subject!r} and matches the "
        "expected visual appearance above.\n"
        "2. has_text: true if ANY visible text, words, letters, brand logos with text, captions, "
        "measurements, price tags, watermarks, URLs, or UI overlays appear anywhere in the image "
        "(must be false for a clean reference).\n"
        f"{single_rule}\n"
        f"4. correct_orientation: true ONLY if {orient_text}\n"
        "5. is_clear: true if the image is sharp, well-lit, unobstructed, and uncropped.\n"
        f"{bg_rule}{extra}\n\n"
        "Respond with ONLY a single JSON object and no other text:\n"
        "{\n"
        '  "matches_subject": true or false,\n'
        '  "has_text": true or false,\n'
        '  "single_reference": true or false,\n'
        '  "correct_orientation": true or false,\n'
        '  "is_clear": true or false,\n'
        '  "clean_background": true or false,\n'
        '  "score": integer 1 to 10,\n'
        '  "reason": "short one-sentence reason"\n'
        "}"
    )


class LocalVLJudge:
    """Client for evaluating images against a local OpenAI-compatible VLM server."""

    def __init__(
        self,
        *,
        api_base: str = "http://localhost:11434/v1",
        api_key: str = "local",
        model: str | None = None,
        auto_pull: bool = True,
        auto_start: bool = True,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.auto_pull = auto_pull
        self.auto_start = auto_start
        self.timeout = timeout
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "LocalVLJudge":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def resolve_model(self) -> str:
        """Return configured model, or auto-select/pull an Ollama VL model."""
        try:
            ensure_ollama_running(
                self._client,
                self.api_base,
                auto_start=self.auto_start,
            )
            if self.model:
                ensure_model_available(
                    self._client,
                    self.api_base,
                    self.model,
                    auto_pull=self.auto_pull,
                )
                return self.model

            tags = list_ollama_tags(self._client, self.api_base)
            if tags is not None:
                self.model = DEFAULT_VL_MODEL
                ensure_model_available(
                    self._client,
                    self.api_base,
                    self.model,
                    auto_pull=self.auto_pull,
                )
                return self.model

            model_ids = list_server_models(self._client, self.api_base, self.api_key)
            picked = pick_vision_model(model_ids, allow_non_vision_fallback=True)
            if not picked:
                raise VLMConnectionError(
                    f"No models reported by {self.api_base}/models. Pull or load a local VL model first "
                    f"(e.g. `ollama pull {DEFAULT_VL_MODEL}`)."
                )
            self.model = picked
            return picked
        except LLMConnectionError as exc:
            raise VLMConnectionError(str(exc)) from exc

    def evaluate(
        self,
        image_b64: str,
        mime_type: str,
        *,
        subject: str,
        subject_spec: SubjectSpec | None = None,
        strict_no_bg: bool = False,
        require_single_item: bool | None = None,
        orientation_rule: str | None = None,
        min_score: int = 7,
        custom_criteria: str | None = None,
    ) -> VLVerdict:
        """Ask the local VLM whether the image qualifies as a clean reference image."""
        model_name = self.resolve_model()
        prompt = build_judge_prompt(
            subject,
            subject_spec=subject_spec,
            strict_no_bg=strict_no_bg,
            require_single_item=require_single_item,
            orientation_rule=orientation_rule,
            custom_criteria=custom_criteria,
        )

        body = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": 300,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                        },
                    ],
                }
            ],
        }

        try:
            resp = self._client.post(
                f"{self.api_base}/chat/completions",
                headers=auth_headers(self.api_key),
                json=body,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise VLMConnectionError(
                f"VLM server returned HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise VLMConnectionError(f"Failed calling VLM server at {self.api_base}: {exc}") from exc

        raw_text = extract_message_text(data)
        parsed = extract_json_object(raw_text)
        if parsed is None:
            refused = is_refusal_response(raw_text)
            reason = (
                "model refused explicit content (switch to an abliterated/uncensored VL checkpoint)"
                if refused
                else f"unparseable VLM response: {raw_text[:120]!r}"
            )
            return VLVerdict(
                accepted=False,
                matches_subject=False,
                has_text=False,
                single_reference=False,
                correct_orientation=False,
                is_clear=False,
                clean_background=False,
                score=0,
                reason=reason,
                refused=refused,
                raw_text=raw_text,
            )

        matches_subject = _as_bool(parsed.get("matches_subject"), default=False)
        has_text = _as_bool(parsed.get("has_text"), default=False)
        single_reference = _as_bool(parsed.get("single_reference"), default=True)
        correct_orientation = _as_bool(parsed.get("correct_orientation"), default=True)
        is_clear = _as_bool(parsed.get("is_clear"), default=False)
        clean_background = _as_bool(parsed.get("clean_background"), default=False)
        score = _as_score(parsed.get("score"))
        reason = str(parsed.get("reason") or "").strip() or "no reason provided"

        accepted = (
            matches_subject
            and not has_text
            and single_reference
            and correct_orientation
            and is_clear
            and clean_background
            and score >= min_score
        )
        return VLVerdict(
            accepted=accepted,
            matches_subject=matches_subject,
            has_text=has_text,
            single_reference=single_reference,
            correct_orientation=correct_orientation,
            is_clear=is_clear,
            clean_background=clean_background,
            score=score,
            reason=reason,
            refused=False,
            raw_text=raw_text,
        )


def _as_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def _as_score(value: Any) -> int:
    try:
        return max(0, min(10, int(round(float(value)))))
    except (TypeError, ValueError):
        return 0
