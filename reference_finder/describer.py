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

DEFAULT_SCENE_ORIENTATION_RULE = (
    "The photograph must be right-side up (camera upright, not rotated sideways or upside down)."
)

GENDER_ALIASES: dict[str, str] = {
    "female": "female",
    "woman": "female",
    "f": "female",
    "male": "male",
    "man": "male",
    "m": "male",
    "trans-woman": "trans-woman",
    "trans-female": "trans-woman",
    "transwoman": "trans-woman",
    "transfemale": "trans-woman",
    "tf": "trans-woman",
    "trans-man": "trans-man",
    "trans-male": "trans-man",
    "transman": "trans-man",
    "transmale": "trans-man",
    "tm": "trans-man",
    "any": "any",
    "all": "any",
    "both": "any",
}

GENDER_DESCRIPTORS: dict[str, str] = {
    "female": "female / woman",
    "male": "male / man",
    "trans-woman": "trans woman (trans female)",
    "trans-man": "trans man (trans male)",
}

GENDER_SEARCH_TERMS: dict[str, str] = {
    "female": "female",
    "male": "male",
    "trans-woman": "trans woman",
    "trans-man": "trans man",
}


def normalize_gender(value: str | None) -> str:
    """Normalize a user-supplied gender flag or alias to a canonical value."""
    if not value:
        return "female"
    key = value.strip().lower().replace("_", "-").replace(" ", "-")
    while "--" in key:
        key = key.replace("--", "-")
    canonical = GENDER_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported gender {value!r}. Choose from: female, male, trans-woman, trans-man, any "
            "(aliases: both, trans-female, trans-male)."
        )
    return canonical


@dataclass(slots=True)
class SubjectSpec:
    """Visual reference specification passed to the VL judge and search expander."""

    query: str
    visual_description: str
    user_description: str = ""
    orientation_rule: str = DEFAULT_ORIENTATION_RULE
    exclude_lookalikes: str = ""
    subject_type: str = "object"
    gender: str = ""
    require_single_item: bool = True
    allow_people: bool = False
    art_mode: bool = False
    allow_grayscale: bool = False
    favorite_hints: str = ""
    search_queries: list[str] = field(default_factory=list)
    used_model: str | None = None
    unloaded: bool = False
    used_fallback: bool = False


def build_describer_prompt(
    query: str,
    *,
    force_scene: bool = False,
    user_description: str | None = None,
    gender: str = "female",
    favorite_hints: str | None = None,
    art_mode: bool = False,
) -> str:
    """Create the prompt asking a local LLM what ``query`` looks like visually."""
    hints: list[str] = []
    if user_description and user_description.strip():
        hints.append(
            f"USER DESCRIPTION / CLARIFICATION: {user_description.strip()!r}.\n"
            f"You MUST interpret {query!r} strictly according to this user description (NOT other meanings "
            "of the word). Note that a short user description may be a franchise, series, or context disambiguator "
            "(e.g. 'pokemon' for 'misty' means the human character Misty from Pokémon, NOT requiring a Pokémon creature "
            "in frame). Preserve EVERY intensity/quantity qualifier verbatim (e.g. if the user asked for "
            "'lots of X' or 'heavy X', require abundant/prominent X in visual_description and explicitly "
            "reject minimal, sparse, small, or faint amounts of X in exclude_lookalikes), exclude unrelated "
            "meanings in exclude_lookalikes, and make EVERY query in search_queries explicitly reflect this "
            "clarified meaning so search engines return matching results."
        )
    if force_scene:
        hints.append(
            "NOTE: The user explicitly marked this as a person/scene query — set subject_type to "
            "'person_or_scene' and allow_people to true."
        )
    norm_gender = normalize_gender(gender)
    if norm_gender in GENDER_DESCRIPTORS:
        label = GENDER_DESCRIPTORS[norm_gender]
        hints.append(
            f"GENDER PREFERENCE (ONLY if subject_type is 'person_or_scene'; IGNORE completely for inanimate 'object' queries): "
            f"Focus on {label} as the primary featured subject/recipient in visual_description and include "
            f"appropriate gender terms in search_queries; exclude wrong-gender primary subjects in exclude_lookalikes."
        )
    if favorite_hints and favorite_hints.strip():
        hints.append(
            "STARRED 'GREAT' EXAMPLES FROM PREVIOUS RUNS:\n"
            f"{favorite_hints.strip()}\n"
            "Prioritize these visual traits, framing, angle, lighting, and subject characteristics in "
            "visual_description and search_queries."
        )
    mode_hint = ("\n".join(hints) + "\n\n") if hints else ""
    return (
        f"You are preparing an objective visual verification specification for an image search "
        f"for the exact subject: {query!r}.\n"
        f"{mode_hint}"
        "First classify subject_type honestly:\n"
        "- 'object': an inanimate physical object, tool, or product (e.g. mug, sword, dildo) "
        "that should be shown alone with NO people, hands, or body parts.\n"
        "- 'person_or_scene': a human, portrait, body part, or human/adult action or scene "
        "(e.g. portrait, cumshot, bukkake, facial cumshot, dancer) where people ARE expected.\n\n"
        "Respond with ONLY a single JSON object:\n"
        "{\n"
        '  "subject_type": "object" or "person_or_scene",\n'
        '  "visual_description": "2-3 objective sentences describing what the exact subject looks like visually in '
        + (
            "clear illustrated, digital art, anime, or furry artwork"
            if art_mode
            else "a clear real photograph"
        )
        + '. Do NOT guess or invent specific outfit colors, clothing, props, or companion creatures that the user did not ask for; if unsure of exact details, keep it concise and faithful to the user\'s literal terms.",\n'
        '  "exclude_lookalikes": "1 concise sentence listing closely related or commonly confused items/scenes and their telltale visual clues to REJECT ('
        + (
            "e.g., rough unfinished sketches, off-topic scenes, or unrelated characters/items — do NOT reject illustrated/drawn/cartoon styles"
            if art_mode
            else "e.g., for plain manual objects reject motorized/buttoned/corded variants; for real human scenes reject cartoons/illustrations, unrelated spa/cosmetic photos, or off-topic scenes"
        )
        + ')",\n'
        '  "require_single_item": true for a single object or solo portrait, false if multiple people/participants are normal,\n'
        '  "allow_people": false for \'object\', true for \'person_or_scene\',\n'
        '  "orientation_rule": "For \'object\': which part must be near TOP edge vs BOTTOM edge (upright, not sideways/upside down). For \'person_or_scene\': the '
        + ("artwork" if art_mode else "photograph")
        + ' must be right-side up (not rotated sideways or upside down).",\n'
        '  "search_queries": ["3 to 5 clean search query variations for this exact subject (if USER DESCRIPTION was provided, include its key disambiguating words in every query). '
        + (
            "Use concise illustrated/booru-friendly terms (e.g. \'anthro female\', \'furry art\'; NEVER add \'photo\', \'real\', \'white background\', \'isolated\', or \'studio photo\')"
            if art_mode
            else "For \'object\' use studio/product terms (e.g. \'<subject> isolated\', \'<subject> white background\', \'<subject> studio photo\'). For \'person_or_scene\' use natural photographic terms (NEVER add \'white background\', \'isolated\', or \'product shot\')"
        )
        + '"]\n'
        "}"
    )


def fallback_subject_spec(
    query: str,
    *,
    orientation_override: str | None = None,
    description_override: str | None = None,
    exclude_override: str | None = None,
    subject_type: str | None = None,
    gender: str = "female",
    require_single_item: bool = True,
    allow_people: bool = False,
    art_mode: bool = False,
) -> SubjectSpec:
    """Build a deterministic fallback specification when no describer model is used."""
    resolved_type = subject_type or ("person_or_scene" if allow_people else "object")
    is_scene = resolved_type == "person_or_scene" or allow_people
    norm_gender = normalize_gender(gender)
    active_gender = norm_gender if (is_scene and norm_gender != "any") else ""
    user_desc = (description_override or "").strip()
    if user_desc:
        desc = user_desc
    elif art_mode:
        desc = f"A clear, unobstructed illustration or digital artwork depicting {query!r}."
    elif is_scene:
        desc = f"A clear, unobstructed real photograph depicting {query!r}."
    else:
        desc = f"A clear, unobstructed visual reference photograph depicting {query!r} as the sole main subject."
    default_orient = DEFAULT_SCENE_ORIENTATION_RULE if is_scene else DEFAULT_ORIENTATION_RULE
    gender_term = GENDER_SEARCH_TERMS.get(active_gender, "")
    base_seed = f"{query} {user_desc}".strip() if user_desc else query
    search_seed = f"{gender_term} {base_seed}".strip() if (is_scene and gender_term) else base_seed
    if art_mode:
        default_queries = [search_seed, f"{search_seed} art", f"{search_seed} illustration"]
    elif is_scene:
        default_queries = [search_seed, f"{search_seed} photo", f"{search_seed} real", f"{search_seed} hd"]
    elif user_desc:
        default_queries = [search_seed, f"{search_seed} isolated", f"{search_seed} studio photo"]
    else:
        default_queries = [
            f"{query} isolated",
            f"{query} white background",
            f"single {query}",
            f"{query} studio photo",
        ]
    return SubjectSpec(
        query=query,
        visual_description=desc,
        user_description=user_desc,
        orientation_rule=orientation_override or default_orient,
        exclude_lookalikes=(exclude_override or "").strip(),
        subject_type="person_or_scene" if is_scene else "object",
        gender=active_gender,
        require_single_item=require_single_item,
        allow_people=is_scene,
        art_mode=art_mode,
        search_queries=default_queries,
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
    gender: str = "female",
    require_single_override: bool | None = None,
    allow_people_override: bool | None = None,
    favorite_hints: str | None = None,
    art_mode: bool = False,
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> SubjectSpec:
    """Call a local model to describe ``query``, then unload it if separate from ``vl_model``.

    When ``description_override`` is provided, it is fed into the describer as the
    authoritative meaning/clarification so subject_type, exclusions, and search queries
    all reflect the user's intent (use ``--no-describe`` to bypass the describer call).
    """
    user_desc_clean = (description_override or "").strip()
    if art_mode and user_desc_clean and 1 <= len(user_desc_clean.split()) <= 2:
        spec = fallback_subject_spec(
            query,
            orientation_override=orientation_override,
            description_override=user_desc_clean,
            exclude_override=exclude_override,
            subject_type="person_or_scene",
            gender=gender,
            require_single_item=True if require_single_override is None else require_single_override,
            allow_people=True if allow_people_override is None else allow_people_override,
            art_mode=True,
        )
        spec.visual_description = (
            f"A clear, unobstructed illustration or digital artwork depicting {query!r} ({user_desc_clean})."
        )
        literal_seed = f"{query} {user_desc_clean}".strip()
        spec.search_queries = [
            literal_seed,
            *[q for q in spec.search_queries if q.lower() != literal_seed.lower()],
        ]
        spec.favorite_hints = (favorite_hints or "").strip()
        return spec

    norm_gender = normalize_gender(gender)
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
                description_override=description_override,
                exclude_override=exclude_override,
                gender=norm_gender,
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
                        "messages": [
                            {
                                "role": "user",
                                "content": build_describer_prompt(
                                    query,
                                    force_scene=bool(allow_people_override),
                                    user_description=description_override,
                                    gender=norm_gender,
                                    favorite_hints=favorite_hints,
                                    art_mode=art_mode,
                                ),
                            }
                        ],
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
                    description_override=description_override,
                    exclude_override=exclude_override,
                    gender=norm_gender,
                    require_single_item=(
                        True if require_single_override is None else require_single_override
                    ),
                    allow_people=False if allow_people_override is None else allow_people_override,
                    art_mode=art_mode,
                )
                spec.used_model = model_name
                spec.unloaded = unloaded
                spec.used_fallback = True
                return spec

            raw_type = str(parsed.get("subject_type") or "").strip().lower()
            is_scene = (
                bool(allow_people_override)
                or "person" in raw_type
                or "scene" in raw_type
                or bool(parsed.get("allow_people", False))
            )
            subject_type = "person_or_scene" if is_scene else "object"
            allow_people_flag = (
                allow_people_override if allow_people_override is not None else is_scene
            )
            active_gender = norm_gender if (is_scene and norm_gender != "any") else ""

            visual_desc = str(parsed.get("visual_description") or "").strip()
            default_orient = (
                DEFAULT_SCENE_ORIENTATION_RULE if is_scene else DEFAULT_ORIENTATION_RULE
            )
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
            user_desc_clean = (description_override or "").strip()
            literal_seed = f"{query} {user_desc_clean}".strip() if user_desc_clean else query.strip()
            if literal_seed:
                seen_q: set[str] = {literal_seed.lower()}
                merged_queries = [literal_seed]
                for q in extra_queries:
                    if q.lower() not in seen_q:
                        seen_q.add(q.lower())
                        merged_queries.append(q)
                extra_queries = merged_queries
            single_flag = (
                require_single_override
                if require_single_override is not None
                else bool(parsed.get("require_single_item", not is_scene))
            )

            fallback = fallback_subject_spec(
                query,
                description_override=description_override,
                gender=norm_gender,
                allow_people=allow_people_flag,
                art_mode=art_mode,
            )
            return SubjectSpec(
                query=query,
                visual_description=visual_desc or fallback.visual_description,
                user_description=(description_override or "").strip(),
                orientation_rule=orientation or default_orient,
                exclude_lookalikes=exclusions,
                subject_type=subject_type,
                gender=active_gender,
                require_single_item=single_flag,
                allow_people=allow_people_flag,
                art_mode=art_mode,
                favorite_hints=(favorite_hints or "").strip(),
                search_queries=extra_queries or fallback.search_queries,
                used_model=model_name,
                unloaded=unloaded,
            )

        return fallback_subject_spec(
            query,
            orientation_override=orientation_override,
            description_override=description_override,
            exclude_override=exclude_override,
            gender=norm_gender,
            allow_people=False if allow_people_override is None else allow_people_override,
        )
    finally:
        if owns_client:
            http.close()
