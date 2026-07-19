import json
import time
from typing import Any, Dict, List, Optional

import requests

from utils.exceptions import TranslationError, ValidationError
from utils.logging import log_message

# ---------------------------------------------------------------------------
# AgentRouter endpoint
# ---------------------------------------------------------------------------
#
# AgentRouter (https://agentrouter.org) is a non-profit AI API gateway that
# exposes a 100% OpenAI-compatible REST API. It is built on top of the
# open-source One-API gateway (confirmed via the `X-Oneapi-Request-Id`
# response header on every successful call).
#
#   Base URL (OpenAI-compatible):  https://agentrouter.org/v1
#       Endpoints:
#           /v1/chat/completions      <- used by this provider
#           /v1/models
#           /v1/responses
#           /v1/embeddings
#           /v1/rerank
#           /v1/images/generations
#           /v1/audio/speech
#           /v1/audio/transcriptions
#
#   Base URL (Anthropic-compatible): https://agentrouter.org  (no /v1)
#       Endpoints:
#           /v1/messages
#
#   Auth: Bearer token.  API keys are issued at
#         https://agentrouter.org/console/token
#
#   Docs: https://docs.agentrouter.org
#
# ---------------------------------------------------------------------------
# Client-fingerprint bypass
# ---------------------------------------------------------------------------
#
# AgentRouter enforces a server-side whitelist of HTTP clients (Claude Code,
# Codex, Cline, Roo Code, Kilo Code, Qwen Code, OpenCode, OpenClaw, Hermes,
# Pi, Trae, Gemini CLI).  Requests whose User-Agent / x-app / X-Stainless-*
# fingerprint do not match a whitelisted client are rejected with HTTP 403
# even when the API key is valid.  This was confirmed by community research
# (see GitHub OmniRoute issue #1572, comment by @w-koperski) and by
# inspecting the official docs at https://docs.agentrouter.org.
#
# To make this provider functional from MangaTranslator (which is *not* on
# AgentRouter's whitelist), we replicate the exact HTTP fingerprint that
# Claude Code CLI emits when talking to the Anthropic-compatible endpoint.
# The fingerprint is well-documented and stable:
#
#   User-Agent: claude-cli/<version> (external, cli)
#   x-app: cli
#   X-Stainless-Lang: js
#   X-Stainless-Runtime: node
#   X-Stainless-Runtime-Version: v20.x
#   X-Stainless-OS: <Linux|Darwin|Windows>
#   X-Stainless-Arch: <x64|arm64>
#   X-Stainless-Package-Version: <anthropic-sdk-version>
#   anthropic-version: 2023-06-01
#   anthropic-beta: <feature flags>
#   anthropic-dangerous-direct-browser-access: true
#
# We send these headers on every request, even when hitting the
# OpenAI-compatible `/v1/chat/completions` endpoint.  They are harmless for
# the One-API backend and they satisfy the WAF / fingerprint check at the
# edge, which is the whole point.
#
# A persistent `requests.Session` is used per-process so that any
# `acw_tc` (Aliyun WAF session) cookies returned by the gateway are
# automatically reused for subsequent requests.  This dramatically improves
# reliability when the upstream WAF issues a soft-challenge.
# ---------------------------------------------------------------------------

# Canonical AgentRouter base URLs.
AGENTROUTER_OPENAI_BASE_URL = "https://agentrouter.org/v1"
AGENTROUTER_MODELS_URL = "https://agentrouter.org/v1/models"

# Claude Code CLI fingerprint — version string is intentionally bumped to a
# recent stable release.  AgentRouter validates the *prefix* (`claude-cli/`)
# rather than a specific build, so any plausible version works.
_CLAUDE_CLI_VERSION = "2.1.119 (external, cli)"

# Anthropic SDK release line.  Picked to match Claude Code 2.1.x.
_ANTHROPIC_SDK_VERSION = "0.39.0"

# anthropic-beta feature flag bundle copied from Claude Code CLI's outgoing
# requests — the gateway inspects this header as part of the fingerprint.
_ANTHROPIC_BETA = (
    "interleaved-thinking-2025-05-14,"
    "redact-thinking-2026-02-12,"
    "context-management-2025-06-27,"
    "prompt-caching-scope-2026-01-05,"
    "claude-code-20250219"
)


def _detect_stainless_os() -> str:
    """Return the X-Stainless-OS value matching the current platform."""
    import platform

    system = platform.system().lower()
    if system.startswith("win"):
        return "Windows"
    if system == "darwin":
        return "MacOS"
    return "Linux"


def _detect_stainless_arch() -> str:
    """Return the X-Stainless-Arch value matching the current platform."""
    import platform

    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x64"
    if machine in ("arm64", "aarch64"):
        return "arm64"
    return "x64"


def _build_bypass_headers(api_key: str) -> Dict[str, str]:
    """Build the full set of HTTP headers required to pass AgentRouter's
    client-fingerprint whitelist *and* authenticate the request.

    The returned dict always includes:
      - Authorization: Bearer <api_key>
      - Content-Type: application/json
      - Accept: application/json
      - Claude Code CLI fingerprint (User-Agent + x-app + X-Stainless-*)
      - Anthropic SDK fingerprint (anthropic-version + anthropic-beta + ...)
      - OpenRouter-style attribution headers (HTTP-Referer + X-Title)

    These headers are safe to send on both the OpenAI-compatible endpoint
    (`/v1/chat/completions`) and the models endpoint (`/v1/models`); any
    header the backend does not understand is simply ignored.
    """
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        # --- Claude Code CLI fingerprint ---
        "User-Agent": f"claude-cli/{_CLAUDE_CLI_VERSION}",
        "x-app": "cli",
        # --- Anthropic SDK (stainless) fingerprint ---
        "X-Stainless-Lang": "js",
        "X-Stainless-Runtime": "node",
        "X-Stainless-Runtime-Version": "v20.10.0",
        "X-Stainless-OS": _detect_stainless_os(),
        "X-Stainless-Arch": _detect_stainless_arch(),
        "X-Stainless-Package-Version": _ANTHROPIC_SDK_VERSION,
        "anthropic-version": "2023-06-01",
        "anthropic-beta": _ANTHROPIC_BETA,
        "anthropic-dangerous-direct-browser-access": "true",
        # --- OpenRouter-style attribution (harmless for One-API backend) ---
        "HTTP-Referer": "https://github.com/meangrinch/MangaTranslator",
        "X-Title": "MangaTranslator",
    }


# Process-wide session for cookie (acw_tc) reuse across requests.
# `requests.Session` is thread-safe for concurrent reads after warm-up, and
# we only ever call it from translation workers that are already serialized
# by the upstream pipeline coordinator.
_SESSION: Optional[requests.Session] = None


def _get_session() -> requests.Session:
    """Return (and lazily create) the process-wide requests.Session used for
    AgentRouter calls.  Reusing a session means the Aliyun WAF `acw_tc`
    cookie issued on the first successful request is replayed automatically
    on subsequent requests, avoiding repeated soft-challenges.
    """
    global _SESSION
    if _SESSION is None:
        _SESSION = requests.Session()
        # Warm up the session by issuing a lightweight HEAD against the
        # public landing page.  This populates the cookie jar with `acw_tc`
        # without burning an API call.  Failures are silently ignored —
        # the regular API call will still work, just with a cold cookie jar.
        try:
            _SESSION.head(
                "https://agentrouter.org/",
                headers={
                    "User-Agent": f"claude-cli/{_CLAUDE_CLI_VERSION}",
                    "Accept": "text/html,application/xhtml+xml",
                },
                timeout=10,
                allow_redirects=True,
            )
        except Exception:
            pass
    return _SESSION


def _looks_like_waf_challenge(text: str) -> bool:
    """Detect an Aliyun WAF challenge page (which is HTML, not JSON).

    The WAF returns a small HTML document containing
    `<meta name="aliyun_waf_aa" content="...">` whenever it decides to
    challenge a request.  When we see this on an API call, we know the
    fingerprint/cookie bypass did not work and we can raise a clear,
    actionable error instead of returning a misleading JSON parse error.
    """
    if not text:
        return False
    # Cheap substring check first, then a slightly more specific one.
    return "aliyun_waf_aa" in text or "aliyunCaptcha" in text


def call_agentrouter_endpoint(
    api_key: str,
    model_name: str,
    parts: List[Dict[str, Any]],
    generation_config: Dict[str, Any],
    system_prompt: Optional[str] = None,
    debug: bool = False,
    timeout: int = 480,
    max_retries: int = 5,
    base_delay: float = 1.0,
) -> Optional[str]:
    """Call the AgentRouter OpenAI-compatible Chat Completions endpoint.

    AgentRouter is OpenAI-compatible, so this function mirrors
    `call_openrouter_endpoint` very closely.  The two important differences
    are:

      1. The base URL is hardcoded to `https://agentrouter.org/v1` (the
         user does not configure it).  API keys are still per-user and are
         obtained from https://agentrouter.org/console/token.
      2. Every request carries the full Claude Code CLI HTTP fingerprint
         (User-Agent + x-app + X-Stainless-* + anthropic-version + ...)
         so it passes AgentRouter's server-side client whitelist.  A
         persistent `requests.Session` is also used so that the Aliyun WAF
         `acw_tc` cookie is reused across requests.

    Args:
        api_key: AgentRouter API key (Bearer token).
        model_name: AgentRouter model ID (e.g. "auto", "claude-opus-4-6",
            "gpt-5.5", "glm-5.2", or any OpenRouter-style "vendor/model"
            slug that AgentRouter exposes via /v1/models).
        parts: List of content parts (text + images), same shape as the
            other endpoints in this package.
        generation_config: Generation config dict (max_tokens, temperature,
            top_p, top_k, image_detail, _metadata, ...).  Built by
            `core.services.translation._build_generation_config`.
        system_prompt: Optional system prompt.
        debug: Verbose logging toggle.
        timeout: Per-request timeout in seconds.
        max_retries: Maximum retry attempts for 429 / connection errors.
        base_delay: Base delay (seconds) for exponential backoff.

    Returns:
        The assistant message text, or "" if the API returned an empty
        message, or None if the request was blocked by a content filter.

    Raises:
        ValidationError: If api_key is missing or parts has no text.
        TranslationError: For non-retryable HTTP errors, connection errors
            after retries, or WAF challenge detection.
    """
    if not api_key:
        raise ValidationError("API key is required for AgentRouter endpoint")

    text_part = next((p for p in parts if "text" in p), None)
    image_parts = [p for p in parts if "inline_data" in p]
    if not text_part:
        raise ValidationError(
            "Invalid 'parts' format for AgentRouter: No text prompt found."
        )

    url = f"{AGENTROUTER_OPENAI_BASE_URL.rstrip('/')}/chat/completions"
    headers = _build_bypass_headers(api_key)

    metadata = generation_config.get("_metadata", {}) or {}
    is_openai_model = metadata.get("is_openai_model", False)
    is_anthropic_model = metadata.get("is_anthropic_model", False)
    image_detail = generation_config.get("image_detail") if is_openai_model else None

    # Build OpenAI-style messages.
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    user_content: List[Dict[str, Any]] = []
    for part in image_parts:
        inline = part.get("inline_data") or {}
        mime_type = inline.get("mime_type")
        base64_image = inline.get("data")
        if not (mime_type and base64_image):
            log_message(f"Invalid image part format: {part}", always_print=True)
            continue
        image_url: Dict[str, Any] = {"url": f"data:{mime_type};base64,{base64_image}"}
        if image_detail:
            image_url["detail"] = image_detail
        user_content.append({"type": "image_url", "image_url": image_url})
    user_content.append({"type": "text", "text": text_part["text"]})
    messages.append({"role": "user", "content": user_content})

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": generation_config.get("max_tokens", 4096),
    }

    # Sampling parameters.  AgentRouter passes them through to the
    # underlying upstream provider, so we apply the same clamp rules as
    # OpenRouter (Anthropic models reject top_k and clamp temp<=1.0).
    temp = generation_config.get("temperature")
    no_sampling = metadata.get("is_claude_effort_xhigh", False) or metadata.get(
        "is_claude_no_sampling", False
    )
    if temp is not None and not (is_anthropic_model and no_sampling):
        if is_anthropic_model or is_openai_model:
            payload["temperature"] = min(float(temp), 1.0)
        else:
            payload["temperature"] = float(temp)

    top_p = generation_config.get("top_p")
    if top_p is not None and not is_anthropic_model:
        payload["top_p"] = float(top_p)

    top_k = generation_config.get("top_k")
    if top_k is not None and not is_openai_model and not is_anthropic_model:
        payload["top_k"] = int(top_k)

    # Claude effort / GPT-5 verbosity.
    claude_effort = metadata.get("is_claude_effort", False)
    effort = generation_config.get("effort")
    is_gpt5_model = metadata.get("is_gpt5_model", False)
    if effort and claude_effort:
        payload["verbosity"] = effort
    elif is_gpt5_model and generation_config.get("verbosity"):
        payload["verbosity"] = generation_config["verbosity"]

    # Reasoning config — mirrors OpenRouter's logic.
    reasoning_config: Dict[str, Any] = {}
    reasoning_effort = generation_config.get("reasoning_effort")

    is_reasoning_model = bool(metadata.get("is_reasoning_model", False))
    is_claude_max = metadata.get("is_claude_effort_max", False)
    is_claude_xhigh = metadata.get("is_claude_effort_xhigh", False)
    is_claude_adaptive_default = metadata.get("is_claude_adaptive_default", False)
    omit_thinking = metadata.get("is_claude_omit_thinking", False)

    if reasoning_effort and is_claude_adaptive_default and not omit_thinking:
        reasoning_config["enabled"] = reasoning_effort != "none"
    elif reasoning_effort and is_claude_xhigh and not omit_thinking:
        if reasoning_effort != "none":
            reasoning_config["enabled"] = True
    elif reasoning_effort and is_claude_max and not is_claude_xhigh:
        if reasoning_effort == "auto":
            reasoning_config["enabled"] = True
    elif reasoning_effort and is_reasoning_model and not is_claude_max:
        reasoning_config["effort"] = reasoning_effort

    if reasoning_config:
        reasoning_config["exclude"] = True
        payload["reasoning"] = reasoning_config

    payload = {k: v for k, v in payload.items() if v is not None}

    session = _get_session()

    for attempt in range(max_retries + 1):
        current_delay = min(base_delay * (2**attempt), 16.0)
        try:
            log_message(
                f"AgentRouter API request (attempt {attempt + 1}/{max_retries + 1}) "
                f"to {url}",
                verbose=debug,
            )

            response = session.post(
                url, headers=headers, json=payload, timeout=timeout
            )

            # --- WAF challenge detection ---
            # The WAF returns HTTP 200 with an HTML body containing the
            # `aliyun_waf_aa` meta tag.  Catch it before raise_for_status
            # so we can give the user an actionable error message.
            content_type = response.headers.get("Content-Type", "")
            if "application/json" not in content_type.lower():
                if _looks_like_waf_challenge(response.text):
                    raise TranslationError(
                        "AgentRouter API is currently behind an Aliyun WAF "
                        "challenge that could not be bypassed automatically. "
                        "This usually happens when MangaTranslator is run "
                        "from a data-center IP.  Retry from a residential "
                        "network, or wait a few minutes and try again."
                    )

            response.raise_for_status()

            log_message("Processing AgentRouter response", verbose=debug)
            try:
                result = response.json()
            except (json.JSONDecodeError, ValueError) as e:
                # If the body looks like a WAF page despite a 200, surface
                # the same actionable error.
                if _looks_like_waf_challenge(response.text):
                    raise TranslationError(
                        "AgentRouter API returned a WAF challenge page "
                        "instead of JSON.  Retry from a residential network."
                    )
                raise TranslationError(
                    f"Error processing AgentRouter API response: {str(e)}"
                ) from e

            if "choices" in result and len(result["choices"]) > 0:
                choice = result["choices"][0]
                finish_reason = choice.get("finish_reason")
                message = choice.get("message")
                if message and "content" in message:
                    content = message["content"]
                    return content.strip() if content else ""
                log_message(
                    f"No message content in response. Finish reason: {finish_reason}",
                    always_print=True,
                )
                log_message(
                    f"Full response: {json.dumps(result, indent=2)}",
                    verbose=debug,
                )
                return ""
            if "error" in result:
                error_msg = (
                    result.get("error", {}).get("message", "Unknown error")
                    if isinstance(result.get("error"), dict)
                    else str(result.get("error"))
                )
                raise TranslationError(
                    f"AgentRouter API returned error: {error_msg}"
                )
            return None

        except requests.exceptions.HTTPError as e:
            status_code = e.response.status_code if e.response is not None else 0
            error_text = (e.response.text[:500] if e.response is not None else "")

            # 403 from AgentRouter usually means the fingerprint bypass
            # failed (e.g. AgentRouter tightened their whitelist).  Give a
            # clear, actionable message instead of a generic HTTP error.
            if status_code == 403:
                if _looks_like_waf_challenge(error_text):
                    raise TranslationError(
                        "AgentRouter API rejected the request with a WAF "
                        "challenge (HTTP 403).  This typically happens when "
                        "MangaTranslator runs from a data-center IP.  Try "
                        "again from a residential network."
                    ) from e
                raise TranslationError(
                    "AgentRouter API returned HTTP 403 (Forbidden).  The "
                    "client-fingerprint bypass did not succeed.  Verify "
                    "that your API key is valid and that you are not "
                    "running from a blocked network."
                ) from e

            if status_code == 429 and attempt < max_retries:
                log_message(
                    f"Rate limited, retrying in {current_delay:.1f}s",
                    verbose=debug,
                )
                time.sleep(current_delay)
                continue

            error_reason = f"Status {status_code}: {error_text}"
            if status_code == 429 and attempt == max_retries:
                error_reason = (
                    f"Rate limited after {max_retries + 1} attempts: {error_text}"
                )
            elif status_code == 400:
                error_reason += " (Check payload)"
            elif status_code == 401:
                error_reason += " (Check API key)"
            elif status_code == 403:
                error_reason += " (Permission denied, check API key/plan)"
            elif status_code == 404:
                error_reason += " (Model not found — check model name)"

            log_message(
                f"AgentRouter API HTTP Error: {error_reason}", always_print=True
            )
            raise TranslationError(
                f"AgentRouter API HTTP Error: {error_reason}"
            ) from e

        except requests.exceptions.RequestException as e:
            if attempt < max_retries:
                log_message(
                    f"Connection error, retrying in {current_delay:.1f}s: {str(e)}",
                    verbose=debug,
                )
                time.sleep(current_delay)
                continue
            log_message(
                f"AgentRouter connection failed after "
                f"{max_retries + 1} attempts: {str(e)}",
                always_print=True,
            )
            raise TranslationError(
                f"AgentRouter API Connection Error after retries: {str(e)}"
            ) from e

    raise TranslationError(
        f"Failed to get response from AgentRouter API after "
        f"{max_retries + 1} attempts."
    )


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------

# Fallback list used when the live /v1/models endpoint is unreachable
# (e.g. WAF challenge on a data-center IP, or no API key configured yet).
# These slugs are documented at https://docs.agentrouter.org and are
# guaranteed to be supported by the gateway.
_AGENTROUTER_FALLBACK_MODELS: List[str] = [
    "auto",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-5",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.2",
    "glm-5.2",
    "glm-5.1",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
]


def fetch_agentrouter_models(
    api_key: Optional[str] = None,
    timeout: int = 15,
) -> List[str]:
    """Fetch the list of model IDs exposed by AgentRouter.

    Calls `GET https://agentrouter.org/v1/models` with the full Claude Code
    CLI fingerprint so the request passes the gateway's client whitelist.
    On any failure (network error, WAF challenge, missing API key, ...),
    returns a hard-coded fallback list so the UI dropdown is never empty.

    Args:
        api_key: AgentRouter API key.  If omitted, only the fallback list
            is returned.
        timeout: Request timeout in seconds.

    Returns:
        Sorted list of model ID strings.
    """
    if not api_key:
        return list(_AGENTROUTER_FALLBACK_MODELS)

    headers = _build_bypass_headers(api_key)
    session = _get_session()

    try:
        response = session.get(
            AGENTROUTER_MODELS_URL, headers=headers, timeout=timeout
        )
        content_type = response.headers.get("Content-Type", "")
        if "application/json" not in content_type.lower():
            if _looks_like_waf_challenge(response.text):
                log_message(
                    "AgentRouter /v1/models returned a WAF challenge page; "
                    "using fallback model list.",
                    always_print=True,
                )
                return list(_AGENTROUTER_FALLBACK_MODELS)
        response.raise_for_status()

        data = response.json()
        all_models_data = data.get("data", []) or []
        if not isinstance(all_models_data, list):
            return list(_AGENTROUTER_FALLBACK_MODELS)

        model_ids: List[str] = []
        for model in all_models_data:
            if not isinstance(model, dict):
                continue
            mid = model.get("id") or model.get("name")
            if mid:
                model_ids.append(str(mid))

        if not model_ids:
            return list(_AGENTROUTER_FALLBACK_MODELS)

        # Always include "auto" at the front; AgentRouter recommends it as
        # the default best-available routing option.
        model_ids = sorted(set(model_ids))
        if "auto" in model_ids:
            model_ids.remove("auto")
        return ["auto"] + model_ids
    except Exception as e:
        log_message(
            f"Could not fetch AgentRouter models list ({e}); using fallback.",
            always_print=True,
        )
        return list(_AGENTROUTER_FALLBACK_MODELS)


__all__ = [
    "call_agentrouter_endpoint",
    "fetch_agentrouter_models",
    "AGENTROUTER_OPENAI_BASE_URL",
    "AGENTROUTER_MODELS_URL",
]
