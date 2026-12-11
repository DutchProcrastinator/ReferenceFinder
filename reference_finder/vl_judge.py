"""Local Vision-Language Model (OpenAI-compatible) image evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from .describer import (
    DEFAULT_ORIENTATION_RULE,
    DEFAULT_SCENE_ORIENTATION_RULE,
    GENDER_DESCRIPTORS,
    SubjectSpec,
)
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
    unload_ollama_model,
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
    is_excluded_lookalike: bool = False
    matches_description: bool = True
    desc_score: int = 10
    has_people: bool = False
    has_effects: bool = False
    orientation: str = "upright"
    depicted_item: str = ""


def build_judge_prompt(
    subject: str,
    *,
    subject_spec: SubjectSpec | None = None,
    strict_no_bg: bool = False,
    require_single_item: bool | None = None,
    allow_people: bool | None = None,
    orientation_rule: str | None = None,
    custom_criteria: str | None = None,
) -> str:
    """Create the strict evaluation prompt for a candidate reference image."""
    spec_desc = (
        subject_spec.visual_description
        if subject_spec and subject_spec.visual_description
        else f"A clear visual reference of {subject!r}."
    )
    user_desc = (
        subject_spec.user_description.strip()
        if subject_spec and subject_spec.user_description
        else ""
    )
    excl_text = (
        subject_spec.exclude_lookalikes.strip()
        if subject_spec and subject_spec.exclude_lookalikes
        else ""
    )
    single_mode = (
        require_single_item
        if require_single_item is not None
        else (subject_spec.require_single_item if subject_spec else True)
    )
    allow_people_mode = (
        allow_people
        if allow_people is not None
        else (subject_spec.allow_people if subject_spec else False)
    )
    is_scene = allow_people_mode or (
        subject_spec is not None and subject_spec.subject_type == "person_or_scene"
    )
    art_mode = bool(subject_spec and subject_spec.art_mode)
    allow_grayscale = bool(subject_spec and subject_spec.allow_grayscale)
    default_orient = DEFAULT_SCENE_ORIENTATION_RULE if is_scene else DEFAULT_ORIENTATION_RULE
    orient_text = (
        orientation_rule
        or (subject_spec.orientation_rule if subject_spec else default_orient)
    )

    single_rule = (
        f"4. single: true ONLY if ONE single {subject!r} is shown (false for 2+ items, lineups, or collages)."
        if single_mode
        else (
            "4. single: true ONLY if single unified artwork (false for comics, comic strips, comic pages, or multi-panel grids/collages)."
            if art_mode
            else "4. single: true ONLY if single unified photo (false for multi-panel collages/grids)."
        )
    )
    if strict_no_bg:
        bg_rule = (
            "7. clean_bg: true ONLY if isolated on a plain, solid, white, transparent, or uniform studio "
            "backdrop with zero props or shadows."
        )
    elif art_mode:
        bg_rule = (
            "7. clean_bg: true for normal illustrated backgrounds, scenery, or plain/gradient backdrops "
            "(false ONLY for messy UI screenshots, website frames, or chaotic collage clutter)."
        )
    elif is_scene:
        bg_rule = (
            "7. clean_bg: true if framing is clean with no distracting overlays, messy borders, or chaotic clutter."
        )
    else:
        bg_rule = (
            "7. clean_bg: true ONLY if background is plain, neutral, or a clean minimal studio surface "
            "(false for cluttered rooms, messy bedding/sheets, busy patterns, extra props, or distracting lifestyle scenery)."
        )
    if art_mode:
        effects_rule = (
            "\n8. effects: true ONLY if edited-in UI icons, red arrows, censor bars, or meme stickers are "
            "pasted over the artwork (set effects=false for normal artistic sparkles, glows, shading, or stylized linework)."
        )
    elif is_scene:
        effects_rule = (
            "\n8. effects: true if ANY edited-in graphics, arrows, icons, stickers, sparkles, motion lines, "
            "decorative borders, or heavy motion blur appear (must be false"
            + (
                "; do NOT reject normal artistic shading or linework"
                if art_mode
                else ""
            )
            + ")."
        )
    else:
        effects_rule = (
            "\n8. effects: true if the object appears in motion/vibrating (motion blur, shaking, ghosting, "
            "or vibrating trails) OR has ANY edited-in graphic effects (vibration wave arcs, motion lines, "
            "ripples, arrows, icons, badges, sparkles, callouts, or borders; must be false — photo must be completely still and unedited)."
        )
    people_rule = (
        ""
        if allow_people_mode
        else "\n9. people: true if ANY person, woman, man, face, hand, fingers, or human body part "
        "appears anywhere in the image (holding, touching, using, or near the object; must be false)."
    )
    people_json = "" if allow_people_mode else ',"people":false'
    if is_scene:
        orient_rule_line = (
            f"5. orient & upright: Classify camera orientation ('upright'|'upside_down'|'sideways'|'tilted'|'other'). "
            f"upright=true ONLY if {orient_text}"
        )
        orient_json = '"orient":"upright","upright":true'
        clear_rule = (
            "6. clear: true ONLY if sharp, well-lit, the entire main subject/face is completely inside the frame, "
            "and completely unobstructed (false if the face or subject is cropped/cut off/incomplete, turned away, "
            "or obstructed by glasses, sunglasses, hands, hair, censor bars, or objects covering features"
            + (
                ""
                if allow_grayscale
                else "; false if black-and-white, grayscale, or monochrome"
            )
            + ")."
        )
    else:
        orient_rule_line = (
            f"5. top_at, orient & upright: Locate expected top/tip ('top'|'bottom'|'left'|'right'|'unclear') "
            f"and classify orient ('upright'|'upside_down'|'sideways'|'tilted'|'other'). "
            f"If base/bottom is at top and tip points down, orient='upside_down' and upright=false. "
            f"upright=true ONLY if {orient_text}"
        )
        orient_json = '"top_at":"top","orient":"upright","upright":true'
        clear_rule = (
            "6. clear: true ONLY if sharp, well-lit, the entire object is completely inside the frame, "
            "and unobstructed (false if any part is cropped/cut off, blocked, or obscured"
            + (
                ""
                if allow_grayscale
                else "; false if black-and-white, grayscale, or monochrome"
            )
            + ")."
        )
    user_desc_header = (
        f"REQUIRED user description (MUST match EVERY word, quantity, and intensity; if it is a franchise/series/context "
        f"disambiguator like 'pokemon', it identifies which character/subject is meant — do NOT require franchise creatures, "
        f"logos, or specific canonical outfits to appear in frame, and do NOT reject for wearing a different outfit or being nude): {user_desc}\n"
        if user_desc
        else ""
    )
    active_gender = (
        subject_spec.gender
        if (is_scene and subject_spec and subject_spec.gender in GENDER_DESCRIPTORS)
        else ""
    )
    gender_header = (
        f"REQUIRED subject gender: {GENDER_DESCRIPTORS[active_gender]} "
        "(match=false if the primary featured subject/recipient is clearly a different gender).\n"
        if active_gender
        else ""
    )
    fav_hints = (
        subject_spec.favorite_hints.strip()
        if subject_spec and subject_spec.favorite_hints
        else ""
    )
    fav_header = (
        f"PREFERRED / STARRED EXAMPLES (favor candidates matching this style, framing, and traits):\n{fav_hints}\n"
        if fav_hints
        else ""
    )
    art_header = (
        "MEDIUM: Illustrated, drawn, anime, or digital artwork is EXPECTED "
        "(do NOT reject for being a drawing/illustration/cartoon).\n"
        if art_mode
        else ""
    )
    match_rule = (
        f"1. item, desc_obs, desc_score, desc_match & match: "
        f"First state what is shown in item (2-5 words) and objectively state in desc_obs (3-6 words) "
        f"the ACTUAL visible amount/intensity compared to {user_desc!r} (e.g. 'tiny smear on lip' vs 'thick heavy coverage across face'). "
        f"Then rate desc_score 1-10 strictly: 1-4=missing/wrong, 5-6=weak/sparse/minimal/far less than requested "
        f"(e.g. small amount or faint droplets when 'lots/heavy' was requested), 7=moderate/borderline, "
        f"8-10=strong, abundant, unmistakable match to EVERY qualifier in {user_desc!r}. "
        f"Set desc_match=true ONLY if desc_score>=8. Set match=true ONLY if strictly {subject!r} AND desc_match=true."
        if user_desc
        else f"1. item & match: Name what is ACTUALLY visible in 2-5 words. match=true ONLY if strictly {subject!r} "
        "matching the expected appearance above."
    )
    desc_match_json = ',"desc_obs":"3-6 words","desc_score":8,"desc_match":true' if user_desc else ""
    excl_header = f"Exclude lookalikes (MUST REJECT): {excl_text}\n" if excl_text else ""
    excl_rule = (
        f"2. lookalike: true if image depicts an excluded variant/cousin item or forbidden feature ({excl_text})."
        if excl_text
        else f"2. lookalike: true if image depicts a closely related subtype instead of exact {subject!r}."
    )
    extra = f"\n10. extra: {custom_criteria}" if custom_criteria else ""

    text_rule = (
        "3. text: set text=false by default in artwork. Set text=true ONLY if it is a comic/comic strip, "
        "has speech bubbles or comic dialogue, huge/obstructive text, a giant center watermark, or a website UI overlay "
        "blocking the main subject (ALWAYS set text=false for artist signatures, handles, URLs, dates, logos, "
        "corner watermarks, sound effects, character names, or background/clothing text)."
        if art_mode
        else "3. text: true if ANY text, letters, logos with text, captions, measurements, watermarks, URLs, or UI appear."
    )

    return (
        f"Strict reference curator for EXACT subject: {subject!r}.\n"
        f"{user_desc_header}"
        f"{gender_header}"
        f"{art_header}"
        f"{fav_header}"
        f"Appearance: {spec_desc}\n"
        f"{excl_header}\n"
        "Inspect the image carefully. Identify what is actually visible and its orientation first, then judge:\n"
        f"{match_rule}\n"
        f"{excl_rule}\n"
        f"{text_rule}\n"
        f"{single_rule}\n"
        f"{orient_rule_line}\n"
        f"{clear_rule}\n"
        f"{bg_rule}{effects_rule}{people_rule}{extra}\n\n"
        "Return ONLY compact single-line JSON (no markdown, 2-6 word item and reason):\n"
        f'{{"item":"2-5 words","lookalike":false,"match":true{desc_match_json},"text":false,"effects":false,"single":true{people_json},'
        f'{orient_json},"clear":true,"clean_bg":true,'
        '"score":8,"reason":"3-6 words"}'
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
        self._client = client or httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def unload(self) -> bool:
        """Request Ollama to immediately unload the active VL model from VRAM."""
        if not self.model:
            return False
        return unload_ollama_model(self._client, self.api_base, self.model)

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
        allow_people: bool | None = None,
        orientation_rule: str | None = None,
        min_score: int = 7,
        custom_criteria: str | None = None,
    ) -> VLVerdict:
        """Ask the local VLM whether the image qualifies as a clean reference image."""
        model_name = self.resolve_model()
        allow_people_mode = (
            allow_people
            if allow_people is not None
            else (subject_spec.allow_people if subject_spec else False)
        )
        prompt = build_judge_prompt(
            subject,
            subject_spec=subject_spec,
            strict_no_bg=strict_no_bg,
            require_single_item=require_single_item,
            allow_people=allow_people_mode,
            orientation_rule=orientation_rule,
            custom_criteria=custom_criteria,
        )

        body = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": 240,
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

        has_user_desc = bool(subject_spec and subject_spec.user_description.strip())
        depicted_item = str(parsed.get("item") or parsed.get("depicted_item") or "").strip()
        is_excluded_lookalike = _as_bool(
            parsed.get("lookalike") if "lookalike" in parsed else parsed.get("is_excluded_lookalike"),
            default=False,
        )
        matches_subject = _as_bool(
            parsed.get("match") if "match" in parsed else parsed.get("matches_subject"),
            default=False,
        )
        if has_user_desc:
            raw_desc_match = _as_bool(
                parsed.get("desc_match") if "desc_match" in parsed else parsed.get("matches_description"),
                default=False,
            )
            if "desc_score" in parsed:
                desc_score = _as_score(parsed.get("desc_score"))
            else:
                desc_score = 10 if raw_desc_match else 0
            min_desc_score = max(8, min_score)
            matches_description = raw_desc_match and desc_score >= min_desc_score
        else:
            desc_score = 10
            matches_description = _as_bool(
                parsed.get("desc_match") if "desc_match" in parsed else parsed.get("matches_description"),
                default=True,
            )
        if is_excluded_lookalike:
            matches_subject = False

        has_text = _as_bool(
            parsed.get("text") if "text" in parsed else parsed.get("has_text"),
            default=False,
        )
        has_effects = _as_bool(
            parsed.get("effects") if "effects" in parsed else parsed.get("has_effects"),
            default=False,
        )
        has_people = (
            False
            if allow_people_mode
            else _as_bool(
                parsed.get("people") if "people" in parsed else parsed.get("has_people"),
                default=False,
            )
        )
        single_reference = _as_bool(
            parsed.get("single") if "single" in parsed else parsed.get("single_reference"),
            default=True,
        )
        raw_orientation = (
            str(parsed.get("orient") or parsed.get("orientation") or "")
            .strip()
            .lower()
            .replace(" ", "_")
        )
        top_part_location = (
            str(parsed.get("top_at") or parsed.get("top_part_location") or "").strip().lower()
        )
        correct_orientation = _as_bool(
            parsed.get("upright") if "upright" in parsed else parsed.get("correct_orientation"),
            default=True,
        )

        is_scene = allow_people_mode or (
            subject_spec is not None and subject_spec.subject_type == "person_or_scene"
        )
        # In default upright mode (no custom --orientation override), enforce consistency
        # between spatial grounding fields and correct_orientation so upside-down/sideways
        # images cannot pass via yes-bias.
        if not orientation_rule:
            if raw_orientation and raw_orientation != "upright":
                correct_orientation = False
            if not is_scene and top_part_location in {"bottom", "left", "right"}:
                correct_orientation = False

        is_clear = _as_bool(
            parsed.get("clear") if "clear" in parsed else parsed.get("is_clear"),
            default=False,
        )
        clean_background = _as_bool(
            parsed.get("clean_bg") if "clean_bg" in parsed else parsed.get("clean_background"),
            default=False,
        )
        score = _as_score(parsed.get("score"))
        reason = str(parsed.get("reason") or "").strip() or "no reason provided"

        accepted = (
            matches_subject
            and matches_description
            and not is_excluded_lookalike
            and not has_people
            and not has_effects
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
            is_excluded_lookalike=is_excluded_lookalike,
            matches_description=matches_description,
            desc_score=desc_score,
            has_people=has_people,
            has_effects=has_effects,
            orientation=raw_orientation or ("upright" if correct_orientation else "other"),
            depicted_item=depicted_item,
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
