from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .grok_core import (
    BetterGrokError,
    BetterGrokRequest,
    GrokContentModerationError,
    GrokHTTPError,
    is_content_moderation_message,
)
from .grok_files import configured_file_ttl_seconds, grok_file_cache
from .grok_rate_limit import GrokRateLimitError, GrokRequestCancelled, grok_rate_limit_coordinator

logger = logging.getLogger(__name__)

BASE_URL = "https://api.x.ai/v1"
USER_AGENT = "ComfyUI-Better-Gemini/1.6.0 (https://github.com/ttulttul/Better-Gemini)"
# Bundled fallbacks from https://docs.grok.com/docs/models; the node dropdown also
# merges whatever the live /image-generation-models and /language-models endpoints return.
DEFAULT_MODEL = "grok-imagine-image-2.0"
DEFAULT_IMAGE_MODELS = [
    "grok-imagine-image-2.0",
    "grok-imagine-image",
]
DEFAULT_TEXT_MODELS = [
    "grok-4.7",
    "grok-4.6",
    "grok-4.5",
    "grok-4.3",
    "grok-4.20-0309-reasoning",
    "grok-4.20-0309-non-reasoning",
    "grok-4.20-multi-agent-0309",
]
# Names offered by earlier releases. They stay in the dropdown (after the current
# models) so saved workflows still validate when the live model list is unavailable,
# e.g. with an OAuth-only login. xAI decides whether they still resolve.
LEGACY_MODELS = [
    "grok-imagine-image-pro",
    "grok-imagine-image-quality",
    "grok-latest",
    "grok-4",
    "grok-4-fast-non-reasoning",
    "grok-3-mini",
    "grok-code-fast-1",
]
DEFAULT_MODELS = list(dict.fromkeys([*DEFAULT_IMAGE_MODELS, *DEFAULT_TEXT_MODELS, *LEGACY_MODELS]))
_MODEL_LIST_CACHE: dict[str, tuple[float, list[str]]] = {}
_MODEL_LIST_CACHE_TTL_S = 10 * 60

IMAGE_TRANSPORTS: tuple[str, ...] = ("files_api", "inline")
FILES_BUCKET = "xai-files"
DEFERRED_POLL_BUCKET = "xai-image-results"
DEFERRED_POLL_INITIAL_S = 1.0
DEFERRED_POLL_MAX_S = 5.0
DEFERRED_POLL_BACKOFF = 1.5
DEFAULT_DEFERRED_TIMEOUT_S = 15 * 60
# How long a freshly submitted deferred request may keep returning 404 before we
# conclude its result endpoint is unreachable for this credential.
DEFERRED_NOT_FOUND_GRACE_S = 30.0
OAUTH_CREDENTIAL_SCOPE = "xai-oauth"
DOWNLOAD_TIMEOUT_S = 120.0


def _deferred_timeout_seconds() -> float:
    raw_value = os.environ.get("BETTER_GROK_DEFERRED_TIMEOUT_SECONDS")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_DEFERRED_TIMEOUT_S
    try:
        value = float(raw_value)
    except ValueError:
        logger.warning(
            "Ignoring invalid BETTER_GROK_DEFERRED_TIMEOUT_SECONDS=%r; using %.0f.",
            raw_value,
            DEFAULT_DEFERRED_TIMEOUT_S,
        )
        return DEFAULT_DEFERRED_TIMEOUT_S
    return max(1.0, value)


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _data_uri_from_bytes(image_bytes: bytes, *, mime_type: str = "image/png") -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def _extract_error_message(body: str) -> str:
    if not body:
        return "empty error response"
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body.strip() or "empty error response"

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, str) and error.strip():
            return error.strip()
        if isinstance(error, dict):
            message = error.get("message") or error.get("error")
            if isinstance(message, str) and message.strip():
                return message.strip()
        message = payload.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()

    return body.strip() or "empty error response"


def _extract_error_payload(body: str) -> dict[str, Any] | None:
    if not body:
        return None
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _build_headers(
    *,
    api_key: str,
    has_payload: bool,
    content_type: str = "application/json",
) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "User-Agent": USER_AGENT,
    }
    if has_payload:
        headers["Content-Type"] = content_type
    return headers


def _retry_after_seconds(headers: Any) -> float | None:
    if headers is None:
        return None
    raw_value = headers.get("Retry-After")
    if not isinstance(raw_value, str) or not raw_value.strip():
        return None
    value = raw_value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def _request_json_once(
    *,
    method: str,
    path: str,
    api_key: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 120.0,
    raw_body: bytes | None = None,
    content_type: str | None = None,
) -> Any:
    """Send one xAI API request. ``raw_body``/``content_type`` override the JSON ``payload``."""
    url = f"{BASE_URL}{path}"
    data = None
    if raw_body is not None:
        if content_type is None:
            raise ValueError("content_type is required with raw_body")
        data = raw_body
        headers = _build_headers(api_key=api_key, has_payload=True, content_type=content_type)
    else:
        headers = _build_headers(api_key=api_key, has_payload=payload is not None)
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")

    request = Request(url=url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout_s) as response:
            body = response.read().decode("utf-8")
    except HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        error_payload = _extract_error_payload(body)
        message = _extract_error_message(body)
        logger.error("xAI API request failed: %s %s -> %s", method, path, message)

        if e.code == 429:
            raise GrokRateLimitError(
                f"xAI API request failed (429) for {path}: {message}",
                retry_after_seconds=_retry_after_seconds(e.headers),
            ) from e

        if (
            e.code == 403
            and isinstance(error_payload, dict)
            and error_payload.get("error_code") == 1010
        ):
            raise BetterGrokError(
                "xAI API request failed (403) for "
                f"{path}: Cloudflare blocked the default client signature. "
                "The node now sends an explicit application User-Agent; restart ComfyUI and retry. "
                f"Original response: {message}"
            ) from e

        if 400 <= e.code < 500 and is_content_moderation_message(message):
            raise GrokContentModerationError(
                f"xAI API request failed ({e.code}) for {path}: {message}",
                status_code=e.code,
            ) from e

        raise GrokHTTPError(
            f"xAI API request failed ({e.code}) for {path}: {message}",
            status_code=e.code,
        ) from e
    except URLError as e:
        logger.error("xAI API request failed: %s %s -> %s", method, path, e)
        raise BetterGrokError(f"xAI API request failed for {path}: {e}") from e

    if not body.strip():
        return {}
    return json.loads(body)


def _request_json(
    *,
    method: str,
    path: str,
    api_key: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 120.0,
    bucket: str | None = None,
    raw_body: bytes | None = None,
    content_type: str | None = None,
    _cancel_event: threading.Event | None = None,
) -> Any:
    """Send an xAI request through the process-wide rate-limit coordinator.

    Requests share a coordinator bucket: ``bucket`` if given, else the payload's
    model, else the path.
    """
    if bucket is None:
        model = payload.get("model") if isinstance(payload, dict) else None
        bucket = model if isinstance(model, str) and model.strip() else path
    once_kwargs: dict[str, Any] = {
        "method": method,
        "path": path,
        "api_key": api_key,
        "payload": payload,
        "timeout_s": timeout_s,
    }
    if raw_body is not None:
        once_kwargs["raw_body"] = raw_body
        once_kwargs["content_type"] = content_type
    execute_kwargs: dict[str, Any] = {
        "model": bucket,
        "operation": lambda: _request_json_once(**once_kwargs),
    }
    if _cancel_event is not None:
        execute_kwargs["cancel_event"] = _cancel_event
    return grok_rate_limit_coordinator.execute(
        **execute_kwargs,
    )


def _encode_multipart(
    *,
    fields: list[tuple[str, str]],
    file_field: str,
    filename: str,
    file_bytes: bytes,
    file_content_type: str,
) -> tuple[bytes, str]:
    """Encode a multipart/form-data body. Plain fields precede the file part, as xAI requires."""
    boundary = f"----BetterGrok{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
            f"Content-Type: {file_content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def upload_file_sync(
    *,
    api_key: str,
    file_bytes: bytes,
    filename: str,
    content_type: str = "image/png",
    expires_after_s: int | None = None,
    _cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Upload a file with ``POST /v1/files`` and return the xAI file object."""
    fields: list[tuple[str, str]] = [("purpose", "assistants")]
    if expires_after_s is not None:
        fields.append(("expires_after", str(int(expires_after_s))))
    body, multipart_type = _encode_multipart(
        fields=fields,
        file_field="file",
        filename=filename,
        file_bytes=file_bytes,
        file_content_type=content_type,
    )
    logger.debug("Uploading %s (%d bytes) to xAI Files API.", filename, len(file_bytes))
    request_kwargs: dict[str, Any] = {
        "method": "POST",
        "path": "/files",
        "api_key": api_key,
        "bucket": FILES_BUCKET,
        "raw_body": body,
        "content_type": multipart_type,
        "timeout_s": 300.0,
    }
    if _cancel_event is not None:
        request_kwargs["_cancel_event"] = _cancel_event
    response = _request_json(**request_kwargs)
    if not isinstance(response, dict) or not isinstance(response.get("id"), str):
        raise BetterGrokError(f"xAI Files API upload returned an unexpected response: {response!r}")
    logger.info("Uploaded %s to xAI Files API as %s.", filename, response["id"])
    return response


def file_is_usable_sync(
    *,
    api_key: str,
    file_id: str,
    _cancel_event: threading.Event | None = None,
) -> bool:
    """Return whether ``file_id`` still exists for this credential (``GET /v1/files/{id}``)."""
    request_kwargs: dict[str, Any] = {
        "method": "GET",
        "path": f"/files/{file_id}",
        "api_key": api_key,
        "bucket": FILES_BUCKET,
    }
    if _cancel_event is not None:
        request_kwargs["_cancel_event"] = _cancel_event
    try:
        response = _request_json(**request_kwargs)
    except GrokHTTPError as e:
        if e.status_code in {401, 403, 404}:
            logger.debug("xAI file %s is not usable (%d).", file_id, e.status_code)
            return False
        raise
    expires_at = response.get("expires_at") if isinstance(response, dict) else None
    if isinstance(expires_at, (int, float)) and expires_at <= time.time():
        return False
    return True


def get_or_upload_image_file_id_sync(
    *,
    api_key: str,
    image_bytes: bytes,
    _cancel_event: threading.Event | None = None,
) -> str:
    """Return an xAI file id for ``image_bytes``, reusing a previous upload of the same content."""
    ttl_s = configured_file_ttl_seconds()
    return grok_file_cache.get_or_upload(
        image_bytes,
        api_key=api_key,
        upload=lambda data, filename: upload_file_sync(
            api_key=api_key,
            file_bytes=data,
            filename=filename,
            content_type="image/png",
            expires_after_s=ttl_s,
            _cancel_event=_cancel_event,
        ),
        verify=lambda file_id: file_is_usable_sync(
            api_key=api_key,
            file_id=file_id,
            _cancel_event=_cancel_event,
        ),
    )


def _parse_model_names(payload: Any) -> list[str]:
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return []

    names: list[str] = []
    for model in models:
        if not isinstance(model, dict):
            continue
        model_id = model.get("id")
        if isinstance(model_id, str) and model_id:
            names.append(model_id)
        aliases = model.get("aliases")
        if isinstance(aliases, list):
            names.extend(alias for alias in aliases if isinstance(alias, str) and alias)

    return sorted(dict.fromkeys(names))


def _model_list_cache_key(*, api_key: str, model_type: str) -> str:
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return f"{model_type}:{digest}"


def list_models_sync(
    *,
    api_key: str | None,
    model_type: str = "all",
    cache_ttl_s: int = _MODEL_LIST_CACHE_TTL_S,
) -> list[str]:
    resolved_api_key = api_key or _first_env("XAI_API_KEY")
    if not resolved_api_key:
        raise BetterGrokError("No API key provided. Set `XAI_API_KEY` or pass `api_key`.")
    if model_type not in {"all", "image", "language"}:
        raise BetterGrokError(f"Unsupported Grok model listing type: {model_type!r}")

    cache_key = _model_list_cache_key(api_key=resolved_api_key, model_type=model_type)
    now = time.monotonic()
    if cache_ttl_s > 0:
        cached = _MODEL_LIST_CACHE.get(cache_key)
        if cached is not None:
            cached_at, models = cached
            if now - cached_at < cache_ttl_s:
                logger.debug("Using cached xAI %s model list (%d models).", model_type, len(models))
                return list(models)

    paths: list[str]
    if model_type == "image":
        paths = ["/image-generation-models"]
    elif model_type == "language":
        paths = ["/language-models"]
    else:
        paths = ["/image-generation-models", "/language-models"]

    models: list[str] = []
    for path in paths:
        payload = _request_json(method="GET", path=path, api_key=resolved_api_key)
        models.extend(_parse_model_names(payload))
    models = sorted(dict.fromkeys(models))
    if cache_ttl_s > 0:
        _MODEL_LIST_CACHE[cache_key] = (now, models)
    return list(models)


def _inline_image_refs(request: BetterGrokRequest) -> list[dict[str, Any]]:
    """Image references that embed every ComfyUI input image as a base64 data URI."""
    return [{"type": "image_url", "url": _data_uri_from_bytes(image)} for image in request.input_images]


def _url_image_refs(request: BetterGrokRequest) -> list[dict[str, Any]]:
    return [{"type": "image_url", "url": url} for url in request.input_image_urls]


def _build_image_request(
    request: BetterGrokRequest,
    *,
    image_refs: list[dict[str, Any]] | None = None,
    deferred: bool = False,
) -> tuple[str, dict[str, Any], str]:
    """Build the path and JSON body for an xAI image generation or edit.

    ``image_refs`` replaces the inline data-URI references for ``request.input_images``
    (e.g. with ``{"file_id": ...}`` objects from the Files API). URL inputs are always
    appended after the uploaded images, so ``<IMAGE_n>`` numbering follows that order.
    Deferred requests only support ``response_format: "url"``.
    """
    payload: dict[str, Any] = {
        "model": request.model,
        "prompt": request.prompt,
        "response_format": "url" if deferred else "b64_json",
    }
    if deferred:
        payload["deferred"] = True
    if request.aspect_ratio:
        payload["aspect_ratio"] = request.aspect_ratio
    if request.resolution:
        payload["resolution"] = request.resolution
    if request.n > 1:
        payload["n"] = request.n

    if image_refs is None:
        image_refs = _inline_image_refs(request)
    images = [*image_refs, *_url_image_refs(request)]
    if images:
        if len(images) == 1:
            payload["image"] = images[0]
        else:
            payload["images"] = images
        return "/images/edits", payload, "edit"

    return "/images/generations", payload, "generation"


def _build_text_input(request: BetterGrokRequest) -> list[dict[str, Any]]:
    if not request.input_image_count:
        return [{"role": "user", "content": request.prompt}]

    content: list[dict[str, Any]] = [{"type": "input_text", "text": request.prompt}]
    for image in request.input_images:
        content.append(
            {
                "type": "input_image",
                "image_url": _data_uri_from_bytes(image),
            }
        )
    for url in request.input_image_urls:
        content.append({"type": "input_image", "image_url": url})
    return [{"role": "user", "content": content}]


def _build_text_request(request: BetterGrokRequest) -> dict[str, Any]:
    return {
        "model": request.model,
        "store": False,
        "reasoning": {"effort": request.reasoning_effort},
        "input": _build_text_input(request),
    }


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    texts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") in {"text", "output_text"}:
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return "\n\n".join(texts).strip()


def _extract_responses_text(response: Any) -> tuple[str, str]:
    if not isinstance(response, dict):
        return "", ""

    model_used = response.get("model")
    if not isinstance(model_used, str) or not model_used.strip():
        model_used = ""

    output_text = response.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return model_used, output_text.strip()

    output = response.get("output")
    if not isinstance(output, list):
        return model_used, ""

    texts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "output_text":
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
            continue
        if item_type not in {"message", "assistant_message"}:
            continue
        text = _extract_text_content(item.get("content"))
        if text:
            texts.append(text)
    return model_used, "\n\n".join(texts).strip()


def _extract_chat_text(response: Any) -> tuple[str, str]:
    return _extract_responses_text(response)


def _decode_b64_json(item: Any) -> bytes | None:
    if not isinstance(item, dict):
        return None
    b64_payload = item.get("b64_json") or item.get("b64Json")
    if not isinstance(b64_payload, str) or not b64_payload:
        return None
    return base64.b64decode(b64_payload)


def generate_images_sync(
    *,
    api_key: str | None,
    request: BetterGrokRequest,
    _cancel_event: threading.Event | None = None,
) -> tuple[str, list[bytes]]:
    resolved_api_key = api_key or _first_env("XAI_API_KEY")
    if not resolved_api_key:
        raise BetterGrokError("No API key provided. Set `XAI_API_KEY` or pass `api_key`.")

    path, payload, mode = _build_image_request(request)
    logger.info(
        "Calling xAI image API with model=%s mode=%s n=%d input_images=%d",
        request.model,
        mode,
        request.n,
        request.input_image_count,
    )
    request_kwargs: dict[str, Any] = {
        "method": "POST",
        "path": path,
        "api_key": resolved_api_key,
        "payload": payload,
    }
    if _cancel_event is not None:
        request_kwargs["_cancel_event"] = _cancel_event
    response = _request_json(**request_kwargs)
    images = _collect_response_images(response, _cancel_event=_cancel_event)
    return _summarize_image_response(response, request=request, mode=mode, images=images)


def _download_image_sync(url: str, *, _cancel_event: threading.Event | None = None) -> bytes:
    """Fetch a generated image from the URL xAI returned (deferred results use URLs)."""
    if _cancel_event is not None and _cancel_event.is_set():
        raise GrokRequestCancelled("xAI image download was cancelled")
    if url.startswith("data:"):
        _, _, encoded = url.partition(",")
        return base64.b64decode(encoded)
    request = Request(
        url=url,
        headers={"User-Agent": USER_AGENT, "Accept": "image/*", "Accept-Encoding": "identity"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
            data = response.read()
    except HTTPError as e:
        raise BetterGrokError(f"Downloading generated Grok image failed ({e.code}): {url[:120]}") from e
    except URLError as e:
        raise BetterGrokError(f"Downloading generated Grok image failed: {e}") from e
    logger.debug("Downloaded %d-byte Grok image from %s", len(data), url[:120])
    return data


def _collect_response_images(
    response: Any,
    *,
    _cancel_event: threading.Event | None = None,
) -> list[bytes]:
    """Decode ``b64_json`` items and download ``url`` items from an image response."""
    data = response.get("data") if isinstance(response, dict) else None
    if not isinstance(data, list):
        return []
    images: list[bytes] = []
    for item in data:
        decoded = _decode_b64_json(item)
        if decoded:
            images.append(decoded)
            continue
        if isinstance(item, dict):
            url = item.get("url")
            if isinstance(url, str) and url:
                images.append(_download_image_sync(url, _cancel_event=_cancel_event))
            storage_error = item.get("storage_error")
            if storage_error:
                logger.warning("xAI reported an image storage error: %s", storage_error)
    return images


def _summarize_image_response(
    response: Any,
    *,
    request: BetterGrokRequest,
    mode: str,
    images: list[bytes],
) -> tuple[str, list[bytes]]:
    data = response.get("data") if isinstance(response, dict) else None
    if not isinstance(data, list):
        data = []

    revised_prompts: list[str] = []
    for item in data:
        if isinstance(item, dict):
            revised_prompt = item.get("revised_prompt") or item.get("revisedPrompt")
            if isinstance(revised_prompt, str) and revised_prompt.strip():
                revised_prompts.append(revised_prompt.strip())

    notes: list[str] = []
    model_used = response.get("model") if isinstance(response, dict) else None
    if not isinstance(model_used, str) or not model_used.strip():
        model_used = request.model

    if images:
        notes.append(f"Grok {mode} returned {len(images)} image(s) using {model_used}.")
    else:
        notes.append(
            f"xAI returned no images for model {model_used}. The request may have been filtered or the API response may have changed."
        )

    for revised_prompt in revised_prompts:
        if revised_prompt != request.prompt:
            notes.append(f"Revised prompt: {revised_prompt}")
            break

    return "\n\n".join(notes).strip(), images


def generate_text_sync(
    *,
    api_key: str | None,
    request: BetterGrokRequest,
    _cancel_event: threading.Event | None = None,
) -> tuple[str, list[bytes]]:
    resolved_api_key = api_key or _first_env("XAI_API_KEY")
    if not resolved_api_key:
        raise BetterGrokError("No API key provided. Set `XAI_API_KEY` or pass `api_key`.")

    payload = _build_text_request(request)
    logger.info(
        "Calling xAI responses API with model=%s reasoning_effort=%s prompt_images=%d",
        request.model,
        request.reasoning_effort,
        len(request.input_images),
    )
    request_kwargs: dict[str, Any] = {
        "method": "POST",
        "path": "/responses",
        "api_key": resolved_api_key,
        "payload": payload,
    }
    if _cancel_event is not None:
        request_kwargs["_cancel_event"] = _cancel_event
    response = _request_json(**request_kwargs)
    model_used, text = _extract_responses_text(response)
    if text:
        return text, []

    resolved_model = model_used or request.model
    message = (
        f"xAI returned no text for model {resolved_model}. "
        "The request may have been filtered or the API response may have changed."
    )
    logger.warning(message)
    return message, []


def generate_sync(
    *,
    api_key: str | None,
    request: BetterGrokRequest,
    _cancel_event: threading.Event | None = None,
) -> tuple[str, list[bytes]]:
    if "IMAGE" in request.response_modalities:
        return generate_images_sync(
            api_key=api_key,
            request=request,
            _cancel_event=_cancel_event,
        )
    return generate_text_sync(
        api_key=api_key,
        request=request,
        _cancel_event=_cancel_event,
    )


async def _run_sync_with_cancellation(
    function: Callable[..., tuple[str, list[bytes]]],
    **kwargs: Any,
) -> tuple[str, list[bytes]]:
    cancel_event = threading.Event()
    try:
        return await asyncio.to_thread(
            function,
            **kwargs,
            _cancel_event=cancel_event,
        )
    except asyncio.CancelledError:
        cancel_event.set()
        raise


async def _to_thread_cancellable(function: Callable[..., Any], **kwargs: Any) -> Any:
    """Run a blocking call in a worker thread; cancelling the task stops queued/retrying sends."""
    cancel_event = threading.Event()
    try:
        return await asyncio.to_thread(function, **kwargs, _cancel_event=cancel_event)
    except asyncio.CancelledError:
        cancel_event.set()
        raise


def _resolve_image_refs_sync(
    *,
    api_key: str,
    request: BetterGrokRequest,
    image_transport: str,
    _cancel_event: threading.Event | None = None,
) -> list[dict[str, Any]]:
    """Return image references for ``request.input_images``.

    With ``files_api`` each image is uploaded once (content-addressed) and referenced
    by ``file_id``. If the Files API is unavailable for this credential, fall back to
    inline data URIs so the generation still runs.
    """
    if image_transport not in IMAGE_TRANSPORTS:
        raise BetterGrokError(f"Unsupported Grok image transport: {image_transport!r}")
    if image_transport == "inline" or not request.input_images:
        return _inline_image_refs(request)

    refs: list[dict[str, Any]] = []
    for index, image in enumerate(request.input_images):
        try:
            file_id = get_or_upload_image_file_id_sync(
                api_key=api_key,
                image_bytes=image,
                _cancel_event=_cancel_event,
            )
        except BetterGrokError as e:
            logger.warning(
                "xAI Files API unavailable for input image %d (%s); sending it inline instead.",
                index,
                e,
            )
            refs.append({"type": "image_url", "url": _data_uri_from_bytes(image)})
            continue
        refs.append({"file_id": file_id})
    return refs


class DeferredResultUnavailable(BetterGrokError):
    """xAI accepted a deferred request but its result endpoint keeps returning 404."""


def _credential_scope(api_key: str) -> str:
    return "key:" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


class _DeferredSupportRegistry:
    """Remembers, per credential scope, whether deferred results can be retrieved.

    xAI accepted deferred submissions from OAuth bearers but returned 404 from
    ``GET /v1/images/{request_id}`` (Dec 2026). To avoid submitting a whole batch of
    deferred jobs that can never be collected (and then paying again for synchronous
    fallbacks), the first deferred request per scope acts as a probe while the others
    wait for its verdict.
    """

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"

    def __init__(self) -> None:
        self._state: dict[str, str] = {}
        self._probes: dict[tuple[int, str], asyncio.Future[None]] = {}

    def state(self, scope: str) -> str | None:
        return self._state.get(scope)

    async def acquire_probe(self, scope: str) -> bool:
        """Return True if the caller must probe; False once the scope's state is known."""
        loop = asyncio.get_running_loop()
        key = (id(loop), scope)
        while True:
            if scope in self._state:
                return False
            probe = self._probes.get(key)
            if probe is None:
                self._probes[key] = loop.create_future()
                logger.info("Probing xAI deferred image support for this credential before sending the rest of the batch.")
                return True
            # shield: a cancelled waiter must not cancel the shared probe future.
            await asyncio.shield(probe)

    def resolve(self, scope: str, state: str | None) -> None:
        """Record ``state`` (if known) and wake requests waiting on this scope's probe."""
        if state is not None:
            if self._state.get(scope) != state:
                logger.info("xAI deferred image results are %s for this credential.", state)
            self._state[scope] = state
        for key in [key for key in self._probes if key[1] == scope]:
            probe = self._probes.pop(key)
            if not probe.done():
                probe.get_loop().call_soon_threadsafe(_resolve_future, probe)

    def clear(self) -> None:
        self._state.clear()
        self._probes.clear()


def _resolve_future(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


deferred_support = _DeferredSupportRegistry()


def _deferred_request_id(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None
    for key in ("request_id", "requestId", "id"):
        value = response.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _poll_deferred_once_sync(
    *,
    api_key: str,
    request_id: str,
    _cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    request_kwargs: dict[str, Any] = {
        "method": "GET",
        "path": f"/images/{request_id}",
        "api_key": api_key,
        "bucket": DEFERRED_POLL_BUCKET,
    }
    if _cancel_event is not None:
        request_kwargs["_cancel_event"] = _cancel_event
    response = _request_json(**request_kwargs)
    return response if isinstance(response, dict) else {}


async def _await_deferred_result(
    *,
    api_key: str,
    request_id: str,
    timeout_s: float,
    poll_initial_s: float | None = None,
    poll_max_s: float | None = None,
    not_found_grace_s: float | None = None,
    on_reachable: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Poll ``GET /v1/images/{request_id}`` until done/failed, sleeping on the event loop.

    No worker thread is held while waiting; each poll is a short request. A 404 is
    tolerated for ``not_found_grace_s`` after submission (the job may not be visible
    yet); after that :class:`DeferredResultUnavailable` is raised. ``on_reachable`` is
    called once, on the first poll that does not 404.
    """
    poll_initial_s = DEFERRED_POLL_INITIAL_S if poll_initial_s is None else poll_initial_s
    poll_max_s = DEFERRED_POLL_MAX_S if poll_max_s is None else poll_max_s
    not_found_grace_s = DEFERRED_NOT_FOUND_GRACE_S if not_found_grace_s is None else not_found_grace_s
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    deadline = started_at + timeout_s
    interval = poll_initial_s
    polls = 0
    reachable = False
    while True:
        await asyncio.sleep(interval)
        polls += 1
        try:
            response = await _to_thread_cancellable(
                _poll_deferred_once_sync,
                api_key=api_key,
                request_id=request_id,
            )
        except GrokHTTPError as e:
            if e.status_code != 404 or reachable:
                raise
            elapsed = loop.time() - started_at
            if elapsed >= not_found_grace_s:
                raise DeferredResultUnavailable(
                    f"xAI accepted deferred image request {request_id} but GET /v1/images/{request_id} "
                    f"kept returning 404 for {elapsed:.0f}s."
                ) from e
            logger.debug("Deferred xAI image request %s not visible yet (404, %.1fs).", request_id, elapsed)
            interval = min(poll_max_s, max(interval, poll_initial_s) * DEFERRED_POLL_BACKOFF)
            continue
        if not reachable:
            reachable = True
            if on_reachable is not None:
                on_reachable()
        status = str(response.get("status") or "pending").strip().lower()
        if status == "done" or (status not in {"pending", "failed"} and response.get("data")):
            logger.info("Deferred xAI image request %s finished after %d poll(s).", request_id, polls)
            return response
        if status == "failed":
            error = response.get("error")
            if isinstance(error, dict):
                detail = f"{error.get('code', 'error')}: {error.get('message', '')}".strip()
            else:
                detail = str(error or "unknown error")
            message = f"Deferred xAI image request {request_id} failed ({detail})."
            if is_content_moderation_message(detail):
                raise GrokContentModerationError(message, status_code=400)
            raise BetterGrokError(message)
        if status != "pending":
            logger.warning("Unexpected deferred xAI status %r for %s; continuing to poll.", status, request_id)
        if loop.time() >= deadline:
            raise BetterGrokError(
                f"Deferred xAI image request {request_id} did not finish within {timeout_s:.0f}s. "
                "Raise BETTER_GROK_DEFERRED_TIMEOUT_SECONDS to wait longer."
            )
        logger.debug("Deferred xAI image request %s still pending (poll %d).", request_id, polls)
        interval = min(poll_max_s, interval * DEFERRED_POLL_BACKOFF, max(0.0, deadline - loop.time()))


async def _submit_and_collect(
    *,
    api_key: str,
    request: BetterGrokRequest,
    image_refs: list[dict[str, Any]],
    deferred: bool,
    image_transport: str,
    deferred_timeout_s: float | None,
    on_reachable: Callable[[], None] | None = None,
) -> tuple[dict[str, Any] | Any, str]:
    path, payload, mode = _build_image_request(request, image_refs=image_refs, deferred=deferred)
    logger.info(
        "Calling xAI image API with model=%s mode=%s n=%d input_images=%d deferred=%s transport=%s",
        request.model,
        mode,
        request.n,
        request.input_image_count,
        deferred,
        image_transport,
    )
    response = await _to_thread_cancellable(
        _request_json,
        method="POST",
        path=path,
        api_key=api_key,
        payload=payload,
    )
    if deferred and not (isinstance(response, dict) and isinstance(response.get("data"), list)):
        request_id = _deferred_request_id(response)
        if request_id is None:
            raise BetterGrokError(f"xAI deferred image request returned no request_id: {response!r}")
        logger.info("Submitted deferred xAI image request %s.", request_id)
        response = await _await_deferred_result(
            api_key=api_key,
            request_id=request_id,
            timeout_s=deferred_timeout_s if deferred_timeout_s is not None else _deferred_timeout_seconds(),
            on_reachable=on_reachable,
        )
    elif deferred and on_reachable is not None:
        on_reachable()
    return response, mode


async def generate_images_async(
    *,
    api_key: str | None,
    request: BetterGrokRequest,
    deferred: bool = True,
    image_transport: str = "files_api",
    deferred_timeout_s: float | None = None,
    credential_scope: str | None = None,
) -> tuple[str, list[bytes]]:
    """Generate or edit images, optionally via the Files API and deferred mode.

    In deferred mode the POST returns a ``request_id`` immediately; results are polled
    with short GETs and ``asyncio.sleep`` so many requests can run in parallel without
    tying up threads or the per-model in-flight limit.

    If deferred results turn out to be unreachable for this credential, the request is
    resubmitted synchronously (it may be billed twice) and the credential is switched to
    synchronous mode for the rest of the process. ``credential_scope`` groups credentials
    that share that behaviour (e.g. rotating OAuth tokens); it defaults to the key hash.
    """
    resolved_api_key = api_key or _first_env("XAI_API_KEY")
    if not resolved_api_key:
        raise BetterGrokError("No API key provided. Set `XAI_API_KEY` or pass `api_key`.")
    scope = credential_scope or _credential_scope(resolved_api_key)

    image_refs = await _to_thread_cancellable(
        _resolve_image_refs_sync,
        api_key=resolved_api_key,
        request=request,
        image_transport=image_transport,
    )

    is_probe = False
    if deferred:
        if deferred_support.state(scope) is None:
            is_probe = await deferred_support.acquire_probe(scope)
        if deferred_support.state(scope) == _DeferredSupportRegistry.UNSUPPORTED:
            logger.info("Deferred xAI image results are unavailable for this credential; using a synchronous request.")
            deferred = False

    notes: list[str] = []
    try:
        try:
            response, mode = await _submit_and_collect(
                api_key=resolved_api_key,
                request=request,
                image_refs=image_refs,
                deferred=deferred,
                image_transport=image_transport,
                deferred_timeout_s=deferred_timeout_s,
                on_reachable=(lambda: deferred_support.resolve(scope, _DeferredSupportRegistry.SUPPORTED))
                if deferred
                else None,
            )
        except DeferredResultUnavailable as e:
            deferred_support.resolve(scope, _DeferredSupportRegistry.UNSUPPORTED)
            logger.warning(
                "%s Resubmitting synchronously (this image may be billed twice) and using synchronous "
                "requests for this credential from now on.",
                e,
            )
            notes.append(
                "xAI deferred results were unreachable for this credential, so this image was regenerated "
                "synchronously; later requests skip deferred mode."
            )
            response, mode = await _submit_and_collect(
                api_key=resolved_api_key,
                request=request,
                image_refs=image_refs,
                deferred=False,
                image_transport=image_transport,
                deferred_timeout_s=deferred_timeout_s,
            )
    finally:
        if is_probe:
            # Outcome already recorded on success/404; otherwise leave it unknown so the
            # next request probes again, but never leave waiters blocked.
            deferred_support.resolve(scope, None)

    images = await _to_thread_cancellable(_collect_response_images, response=response)
    text, images = _summarize_image_response(response, request=request, mode=mode, images=images)
    if notes:
        text = "\n\n".join([text, *notes]).strip()
    return text, images


async def generate_images(
    *,
    api_key: str | None,
    request: BetterGrokRequest,
    deferred: bool = False,
    image_transport: str = "inline",
    credential_scope: str | None = None,
) -> tuple[str, list[bytes]]:
    if deferred or image_transport != "inline":
        return await generate_images_async(
            api_key=api_key,
            request=request,
            deferred=deferred,
            image_transport=image_transport,
            credential_scope=credential_scope,
        )
    return await _run_sync_with_cancellation(
        generate_images_sync,
        api_key=api_key,
        request=request,
    )


async def generate_content(
    *,
    api_key: str | None,
    request: BetterGrokRequest,
    deferred: bool = False,
    image_transport: str = "inline",
    credential_scope: str | None = None,
) -> tuple[str, list[bytes]]:
    """Generate Grok output. ``deferred``/``image_transport`` only affect IMAGE requests."""
    if "IMAGE" in request.response_modalities:
        return await generate_images(
            api_key=api_key,
            request=request,
            deferred=deferred,
            image_transport=image_transport,
            credential_scope=credential_scope,
        )
    return await _run_sync_with_cancellation(
        generate_sync,
        api_key=api_key,
        request=request,
    )
