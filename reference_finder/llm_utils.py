"""Shared helpers for local OpenAI-compatible and Ollama LLM endpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any
from urllib.parse import urlparse

import httpx

DEFAULT_VL_MODEL = "huihui_ai/qwen3-vl-abliterated:8b-instruct"
DEFAULT_DESC_MODEL = "huihui_ai/qwen3-abliterated:1.7b"

REFUSAL_MARKERS = (
    "i cannot assist",
    "i can't assist",
    "i cannot help",
    "i can't help",
    "i cannot analyze",
    "i can't analyze",
    "i cannot fulfill",
    "i cannot provide",
    "i'm sorry, i can't",
    "i am unable to",
    "against my safety",
    "explicit content",
    "sexually explicit",
    "nsfw content",
)

VISION_MODEL_HINTS = (
    "vl",
    "vision",
    "qwen3-vl",
    "qwen2.5-vl",
    "llava",
    "minicpm",
    "internvl",
    "gemma",
)

SMALL_MODEL_HINTS = (
    "0.5b",
    "0.6b",
    "1b",
    "1.5b",
    "1.7b",
    "2b",
    "3b",
    "4b",
    "mini",
    "tiny",
    "small",
    "nano",
)


class LLMConnectionError(RuntimeError):
    """Raised when a local LLM/VLM server cannot be reached or has no models."""


@dataclass(slots=True)
class VRAMInfo:
    """Detected GPU VRAM capacity and current availability in MiB."""

    total_mb: int
    used_mb: int
    free_mb: int
    source: str


def is_local_url(api_base: str) -> bool:
    """Return True if ``api_base`` points to the local machine."""
    host = (urlparse(api_base).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def detect_gpu_vram(drm_root: Path = Path("/sys/class/drm")) -> VRAMInfo | None:
    """Best-effort detection of the primary GPU's total/used/free VRAM in MiB.

    Checks Linux AMD sysfs (``amdgpu``) first, then ``nvidia-smi``. Returns ``None``
    when VRAM cannot be determined (e.g. CPU-only or unsupported platform).
    """
    best: VRAMInfo | None = None

    # 1. Linux AMD GPUs expose exact byte counters in /sys/class/drm/card*/device/.
    if drm_root.is_dir():
        for total_path in sorted(drm_root.glob("card*/device/mem_info_vram_total")):
            used_path = total_path.with_name("mem_info_vram_used")
            if not used_path.is_file():
                continue
            try:
                total_bytes = int(total_path.read_text(encoding="utf-8").strip())
                used_bytes = int(used_path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            if total_bytes <= 0:
                continue
            total_mb = total_bytes // (1024 * 1024)
            used_mb = max(0, used_bytes // (1024 * 1024))
            free_mb = max(0, total_mb - used_mb)
            candidate = VRAMInfo(total_mb=total_mb, used_mb=used_mb, free_mb=free_mb, source="amdgpu-sysfs")
            if best is None or candidate.total_mb > best.total_mb:
                best = candidate
        if best is not None:
            return best

    # 2. NVIDIA GPUs via nvidia-smi.
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) != 2:
                        continue
                    try:
                        total_mb = int(float(parts[0]))
                        free_mb = int(float(parts[1]))
                    except ValueError:
                        continue
                    if total_mb <= 0:
                        continue
                    used_mb = max(0, total_mb - free_mb)
                    candidate = VRAMInfo(
                        total_mb=total_mb,
                        used_mb=used_mb,
                        free_mb=max(0, free_mb),
                        source="nvidia-smi",
                    )
                    if best is None or candidate.total_mb > best.total_mb:
                        best = candidate
        except (OSError, subprocess.SubprocessError):
            pass

    return best


def recommend_vlm_workers(
    vram: VRAMInfo | None,
    *,
    is_local: bool = True,
    max_auto_workers: int = 3,
    per_extra_worker_mb: int = 2560,
    min_headroom_mb: int = 4096,
    headroom_fraction: float = 0.25,
) -> int:
    """Calculate a conservative VLM concurrency count leaving GPU headroom for the system.

    Reserves at least ``min_headroom_mb`` (4 GiB) or ``headroom_fraction`` (25%) of total
    VRAM for the OS/desktop, and requires ``per_extra_worker_mb`` (2.5 GiB) of remaining
    free VRAM for each additional concurrent VLM worker.
    """
    if not is_local or vram is None or vram.total_mb <= 0:
        return 1
    headroom_mb = max(min_headroom_mb, int(vram.total_mb * headroom_fraction))
    usable_mb = vram.free_mb - headroom_mb
    if usable_mb < per_extra_worker_mb:
        return 1
    extra = usable_mb // per_extra_worker_mb
    return max(1, min(max_auto_workers, 1 + extra))


def auth_headers(api_key: str = "local") -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def ollama_root_url(api_base: str) -> str:
    base = api_base.rstrip("/")
    return base[:-3] if base.endswith("/v1") else base


def is_local_ollama_url(api_base: str) -> bool:
    """Return True if ``api_base`` targets a local Ollama server on port 11434."""
    parsed = urlparse(api_base)
    host = (parsed.hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"} and parsed.port == 11434


def ensure_ollama_running(
    client: httpx.Client,
    api_base: str,
    *,
    auto_start: bool = True,
    startup_timeout: float = 15.0,
    poll_interval: float = 0.3,
) -> bool:
    """Start local ``ollama serve`` in the background if local Ollama is not reachable.

    Returns True if this call started Ollama, or False if it was already running
    (or ``api_base`` does not point to a local Ollama endpoint).
    """
    if not is_local_ollama_url(api_base):
        return False

    root = ollama_root_url(api_base)
    try:
        client.get(f"{root}/api/tags", timeout=2.0)
        return False
    except (httpx.ConnectError, httpx.ConnectTimeout):
        pass
    except httpx.HTTPError:
        return False

    if not auto_start:
        raise LLMConnectionError(
            f"Ollama is not running at {root} and --no-auto-start was set. "
            "Start Ollama manually (`ollama serve`) or omit --no-auto-start."
        )

    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        raise LLMConnectionError(
            f"Could not connect to local Ollama at {root} and 'ollama' was not found on PATH. "
            "Install Ollama (https://ollama.com) or pass --api-base for another local server."
        )

    print(f"Ollama is not running at {root} — starting 'ollama serve' in the background...")
    try:
        proc = subprocess.Popen(
            [ollama_bin, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        raise LLMConnectionError(f"Failed to launch 'ollama serve': {exc}") from exc

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        try:
            resp = client.get(f"{root}/api/tags", timeout=2.0)
            if resp.status_code < 500:
                print(f"Ollama is ready at {root}.")
                return True
        except httpx.HTTPError:
            pass
        if exit_code is not None:
            raise LLMConnectionError(
                f"'ollama serve' exited unexpectedly (code {exit_code}) before {root} became ready. "
                "Run 'ollama serve' manually to inspect its logs."
            )
        time.sleep(poll_interval)

    raise LLMConnectionError(
        f"Started 'ollama serve', but {root} did not become ready within {startup_timeout:.0f}s. "
        "Run 'ollama serve' manually to inspect its logs."
    )


def list_ollama_tags(client: httpx.Client, api_base: str) -> list[str] | None:
    """Return installed Ollama model names via ``GET /api/tags``, or ``None`` if not Ollama."""
    root = ollama_root_url(api_base)
    try:
        resp = client.get(f"{root}/api/tags", timeout=5.0)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        payload = resp.json()
    except httpx.HTTPStatusError:
        return None
    except httpx.HTTPError as exc:
        raise LLMConnectionError(
            f"Could not connect to local model endpoint at {api_base.rstrip('/')}. "
            "Start Ollama (`ollama serve`), llama-server, or LM Studio, or pass --api-base."
        ) from exc

    models = payload.get("models")
    if not isinstance(models, list):
        return None
    return [
        str(item.get("name"))
        for item in models
        if isinstance(item, dict) and item.get("name")
    ]


def list_server_models(
    client: httpx.Client,
    api_base: str,
    api_key: str = "local",
) -> list[str]:
    """Query ``GET {api_base}/models`` and return available model IDs."""
    base = api_base.rstrip("/")
    models_url = f"{base}/models"
    try:
        resp = client.get(models_url, headers=auth_headers(api_key), timeout=10.0)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        raise LLMConnectionError(
            f"Could not connect to local model endpoint at {base}. "
            "Start Ollama (`ollama serve`), llama-server, or LM Studio, or pass --api-base."
        ) from exc

    return [
        item.get("id")
        for item in (payload.get("data") or [])
        if isinstance(item, dict) and item.get("id")
    ]


def model_in_tags(model: str, tags: list[str]) -> bool:
    """Check whether ``model`` matches an installed Ollama tag (normalizing ``:latest``)."""
    if model in tags:
        return True
    if ":" not in model and f"{model}:latest" in tags:
        return True
    if model.endswith(":latest") and model[:-7] in tags:
        return True
    return False


def pull_ollama_model(client: httpx.Client, api_base: str, model: str) -> None:
    """Pull ``model`` into Ollama via ``POST /api/pull`` with progress output."""
    root = ollama_root_url(api_base)
    print(f"Pulling Ollama model {model!r} (this only happens once)...")
    last_pct = -1
    last_status = ""

    try:
        with client.stream(
            "POST",
            f"{root}/api/pull",
            json={"model": model, "stream": True},
            timeout=None,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in event:
                    raise LLMConnectionError(
                        f"Ollama failed pulling {model!r}: {event['error']}"
                    )
                status = str(event.get("status") or "")
                total = event.get("total")
                completed = event.get("completed")
                if isinstance(total, int) and total > 0 and isinstance(completed, int):
                    pct = int((completed * 100) / total)
                    if pct >= last_pct + 10 or pct == 100:
                        last_pct = pct
                        print(f"  pull {model}: {status} ({pct}%)")
                elif status and status != last_status:
                    last_status = status
                    print(f"  pull {model}: {status}")
    except LLMConnectionError:
        raise
    except httpx.HTTPError as exc:
        raise LLMConnectionError(f"Failed pulling Ollama model {model!r}: {exc}") from exc


def ensure_model_available(
    client: httpx.Client,
    api_base: str,
    model: str,
    *,
    auto_pull: bool = True,
) -> None:
    """If ``api_base`` is Ollama and ``model`` is not installed, pull it when ``auto_pull`` is True."""
    tags = list_ollama_tags(client, api_base)
    if tags is None:
        return
    if model_in_tags(model, tags):
        return
    if not auto_pull:
        raise LLMConnectionError(
            f"Ollama model {model!r} is not installed locally and --no-pull was set. "
            f"Run: ollama pull {model}"
        )
    pull_ollama_model(client, api_base, model)


def pick_vision_model(model_ids: list[str], *, allow_non_vision_fallback: bool = True) -> str | None:
    """Select the best vision-capable model ID from ``model_ids`` (preferring abliterated)."""
    vision_matches = [
        candidate
        for candidate in model_ids
        if any(hint in candidate.lower() for hint in VISION_MODEL_HINTS)
    ]
    if vision_matches:
        for candidate in vision_matches:
            if "abliterated" in candidate.lower() or "uncensored" in candidate.lower():
                return candidate
        return vision_matches[0]
    if allow_non_vision_fallback and model_ids:
        return model_ids[0]
    return None


def pick_small_describer_model(model_ids: list[str], vl_model: str | None = None) -> str | None:
    """Pick an installed small non-VL text model (preferring abliterated/uncensored)."""
    small_matches: list[str] = []
    for candidate in model_ids:
        if vl_model and candidate == vl_model:
            continue
        lowered = candidate.lower()
        if any(hint in lowered for hint in SMALL_MODEL_HINTS) and "vl" not in lowered:
            small_matches.append(candidate)

    for candidate in small_matches:
        if "abliterated" in candidate.lower() or "uncensored" in candidate.lower():
            return candidate
    if small_matches:
        return small_matches[0]
    return None


def unload_ollama_model(client: httpx.Client, api_base: str, model: str) -> bool:
    """Request Ollama to immediately unload ``model`` from VRAM (``keep_alive: 0``).

    Returns True if Ollama acknowledged the unload, False otherwise (e.g. non-Ollama server).
    """
    root = ollama_root_url(api_base)
    try:
        resp = client.post(
            f"{root}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=5.0,
        )
        return resp.status_code < 400
    except httpx.HTTPError:
        return False


def extract_message_text(data: dict[str, Any]) -> str:
    """Extract assistant text content from an OpenAI chat completion payload."""
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from a model response (handles think tags and fences)."""
    cleaned = text.strip()
    if not cleaned:
        return None

    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


def is_refusal_response(text: str) -> bool:
    """Return True if the model refused to evaluate due to safety filters."""
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)
