"""Small-model subject describer that loads, generates a visual reference spec, and unloads."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from .llm_utils import (
    DEFAULT_DESC_MODEL,
    LLMConnectionError,
    auth_headers,
    ensure_model_available,
    ensure_ollama_running,
    extract_json_object,
    extract_message_text,
    list_ollama_tags,
    list_server_models,
    pick_small_describer_model,
    unload_ollama_model,
)

DEFAULT_ORIENTATION_RULE = (
    "The main subject must be upright and properly oriented: the top/tip at the top and "
    "the base/bottom at the bottom (not sideways/horizontal, heavily tilted, or upside down)."
)


@dataclass(slots=True)
class SubjectSpec:
    """Visual reference specification passed to the VL judge and search expander."""

    query: str
    visual_description: str
    orientation_rule: str = DEFAULT_ORIENTATION_RULE
    exclude_lookalikes: str = ""
    require_single_item: bool = True
    allow_people: bool = False
    search_queries: list[str] = field(default_factory=list)
    used_model: str | None = None
    unloaded: bool = False
    used_fallback: bool = False


def build_describer_prompt(query: str) -> str:
    """Create the prompt asking a local LLM what ``query`` looks like visually."""
    return (
        f"You are preparing a strict visual verification specification for an artist/reference image search "
        f"for the exact subject: {query!r}.\n"
        "Describe purely objectively what this exact subject looks like in a clean reference photograph, "
        "and clearly distinguish it from closely related or commonly confused items.\n"
        "Respond with ONLY a single JSON object:\n"
        "{\n"
        '  "visual_description": "2-3 concise sentences describing its exact physical shape, parts, texture, and defining visual traits so a vision model can verify it accurately",\n'
        '  "exclude_lookalikes": "1 concise sentence listing closely related or commonly confused items/variants and their telltale visual clues that MUST be rejected (e.g., extra attachments, buttons, controls, screens, cords, or different subtype shapes)",\n'
        '  "require_single_item": true if this is normally a single object/item (false only if it inherently requires multiple people/things),\n'
        '  "allow_people": false if this is an inanimate object/product/animal/place that should be photographed alone with NO people, hands, fingers, or body parts holding or using it (true ONLY if the subject inherently involves a person, human body part, or human action),\n'
        '  "orientation_rule": "Exact upright placement rule naming which part must be near the TOP edge of the photo and which part must be near the BOTTOM edge (not sideways/horizontal, heavily tilted, or upside down)",\n'
        '  "search_queries": ["3 to 5 clean image search queries that find pure examples of this exact subject without text/collages (do NOT mention excluded traits or negatives in the queries), e.g. \'<subject> isolated\', \'<subject> white background\', \'<subject> studio photo\'"]\n'
        "}"
    )


def fallback_subject_spec(
    query: str,
    *,
    orientation_override: str | None = None,
    description_override: str | None = None,
    exclude_override: str | None = None,
    require_single_item: bool = True,
    allow_people: bool = False,
) -> SubjectSpec:
    """Build a deterministic fallback specification when no describer model is used."""
    desc = description_override or (
        f"A clear, unobstructed visual reference photograph depicting {query!r} as the sole main subject."
    )
    return SubjectSpec(
        query=query,
        visual_description=desc,
        orientation_rule=orientation_override or DEFAULT_ORIENTATION_RULE,
        exclude_lookalikes=(exclude_override or "").strip(),
        require_single_item=require_single_item,
        allow_people=allow_people,
        search_queries=[
            f"{query} isolated",
            f"{query} white background",
            f"single {query}",
            f"{query} studio photo",
        ],
    )


def generate_subject_spec(
    query: str,
    *,
    api_base: str = "http://localhost:11434/v1",
    api_key: str = "local",
    desc_model: str | None = None,
    vl_model: str | None = None,
    auto_pull: bool = True,
    auto_start: bool = True,
    orientation_override: str | None = None,
    description_override: str | None = None,
    exclude_override: str | None = None,
    require_single_override: bool | None = None,
    allow_people_override: bool | None = None,
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> SubjectSpec:
    """Call a local model to describe ``query``, then unload it if separate from ``vl_model``."""
    if description_override:
        return fallback_subject_spec(
            query,
            orientation_override=orientation_override,
            description_override=description_override,
            exclude_override=exclude_override,
            require_single_item=True if require_single_override is None else require_single_override,
            allow_people=False if allow_people_override is None else allow_people_override,
        )

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    base = api_base.rstrip("/")
    try:
        ensure_ollama_running(http, base, auto_start=auto_start)
        chosen_model = desc_model
        if chosen_model:
            ensure_model_available(http, base, chosen_model, auto_pull=auto_pull)
        elif vl_model:
            # Reuse the active VL model by default: avoids a second download/VRAM swap and
            # produces far more reliable orientation rules and lookalike exclusions than a 1.7B model.
            chosen_model = vl_model
        else:
            tags = list_ollama_tags(http, base)
            if tags is not None:
                chosen_model = DEFAULT_DESC_MODEL
                ensure_model_available(http, base, chosen_model, auto_pull=auto_pull)
            else:
                model_ids = list_server_models(http, base, api_key)
                chosen_model = (
                    pick_small_describer_model(model_ids, vl_model=vl_model)
                    or (model_ids[0] if model_ids else None)
                )

        if not chosen_model:
            return fallback_subject_spec(
                query,
                orientation_override=orientation_override,
                exclude_override=exclude_override,
                require_single_item=(
                    True if require_single_override is None else require_single_override
                ),
                allow_people=False if allow_people_override is None else allow_people_override,
            )

        models_to_try = [chosen_model]
        if vl_model and vl_model != chosen_model:
            models_to_try.append(vl_model)

        for idx, model_name in enumerate(models_to_try):
            unloaded = False
            raw_text = ""
            try:
                resp = http.post(
                    f"{base}/chat/completions",
                    headers=auth_headers(api_key),
                    json={
                        "model": model_name,
                        "temperature": 0.2,
                        "max_tokens": 800,
                        "reasoning_effort": "none",
                        "messages": [{"role": "user", "content": build_describer_prompt(query)}],
                    },
                    timeout=timeout,
                )
                resp.raise_for_status()
                raw_text = extract_message_text(resp.json())
            except httpx.HTTPError as exc:
                if idx == len(models_to_try) - 1:
                    raise LLMConnectionError(
                        f"Failed calling describer model {model_name!r} at {base}: {exc}"
                    ) from exc
                continue
            finally:
                # Unload a separate describer model so VRAM is free for the VL checkpoint.
                if model_name != vl_model:
                    unloaded = unload_ollama_model(http, base, model_name)

            parsed = extract_json_object(raw_text)
            if parsed is None:
                if idx < len(models_to_try) - 1:
                    continue
                spec = fallback_subject_spec(
                    query,
                    orientation_override=orientation_override,
                    exclude_override=exclude_override,
                    require_single_item=(
                        True if require_single_override is None else require_single_override
                    ),
                    allow_people=False if allow_people_override is None else allow_people_override,
                )
                spec.used_model = model_name
                spec.unloaded = unloaded
                spec.used_fallback = True
                return spec

            visual_desc = str(parsed.get("visual_description") or "").strip()
            orientation = orientation_override or str(parsed.get("orientation_rule") or "").strip()
            generated_excl = str(parsed.get("exclude_lookalikes") or "").strip()
            if exclude_override and generated_excl:
                exclusions = f"{generated_excl} Also exclude: {exclude_override.strip()}"
            else:
                exclusions = (exclude_override or generated_excl).strip()
            raw_queries = parsed.get("search_queries")
            extra_queries = (
                [str(q).strip() for q in raw_queries if isinstance(q, str) and q.strip()]
                if isinstance(raw_queries, list)
                else []
            )
            single_flag = (
                require_single_override
                if require_single_override is not None
                else bool(parsed.get("require_single_item", True))
            )
            allow_people_flag = (
                allow_people_override
                if allow_people_override is not None
                else bool(parsed.get("allow_people", False))
            )

            fallback = fallback_subject_spec(query)
            return SubjectSpec(
                query=query,
                visual_description=visual_desc or fallback.visual_description,
                orientation_rule=orientation or DEFAULT_ORIENTATION_RULE,
                exclude_lookalikes=exclusions,
                require_single_item=single_flag,
                allow_people=allow_people_flag,
                search_queries=extra_queries or fallback.search_queries,
                used_model=model_name,
                unloaded=unloaded,
            )

        return fallback_subject_spec(
            query,
            orientation_override=orientation_override,
            exclude_override=exclude_override,
            allow_people=False if allow_people_override is None else allow_people_override,
        )
    finally:
        if owns_client:
            http.close()
