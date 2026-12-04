from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from typing import Any, Iterable

logger = logging.getLogger(__name__)

_GEMINI_INT32_MAX = 2**31 - 1
_warned_seed_mapping = False


class BetterGeminiError(RuntimeError):
    pass


class BetterGeminiConfigError(ValueError):
    pass


SUPPORTED_ASPECT_RATIOS: tuple[str, ...] = (
    "auto",
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
)

SUPPORTED_IMAGE_RESOLUTIONS: tuple[str, ...] = (
    "auto",
    "1K",
    "2K",
    "4K",
)

SUPPORTED_RESPONSE_MODALITIES: frozenset[str] = frozenset({"IMAGE", "TEXT"})


@dataclass(frozen=True)
class BetterGeminiRequest:
    model: str
    prompt: str
    response_modalities: tuple[str, ...]
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_output_tokens: int | None = None
    seed: int | None = None
    thinking_budget: int | None = None
    image_aspect_ratio: str | None = None
    image_resolution: str | None = None
    image_width: int | None = None
    image_height: int | None = None
    input_images: tuple[bytes, ...] = ()


def normalize_seed(seed: int) -> int | None:
    """
    Normalize a ComfyUI-style seed into the int32 range expected by Gemini.

    The Gemini API expects `generation_config.seed` to be a protobuf int32. ComfyUI
    commonly uses 64-bit seeds, so we deterministically fold larger values into
    the supported range.
    """

    global _warned_seed_mapping

    if not seed or seed < 0:
        return None
    if seed <= _GEMINI_INT32_MAX:
        return seed

    normalized = seed % (2**31)
    if normalized == 0:
        normalized = 1

    if not _warned_seed_mapping:
        logger.warning(
            "Seed %s is outside Gemini's int32 range; mapping to %s (seed %% 2**31).",
            seed,
            normalized,
        )
        _warned_seed_mapping = True
    else:
        logger.debug("Seed %s mapped to int32 %s.", seed, normalized)
    return normalized


def thinking_budget_from_difficulty(difficulty: str) -> int | None:
    if not difficulty or difficulty == "auto":
        return None
    mapping = {
        "low": 1024,
        "medium": 4096,
        "high": 8192,
    }
    if difficulty not in mapping:
        raise BetterGeminiConfigError(f"Unsupported thinking difficulty: {difficulty!r}")
    return mapping[difficulty]


def build_request(
    *,
    model: str,
    prompt: str,
    response_modalities: str,
    aspect_ratio: str = "auto",
    resolution: str = "auto",
    width: int = 0,
    height: int = 0,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    max_output_tokens: int | None = None,
    thinking_difficulty: str = "auto",
    thinking_budget: int = 0,
    seed: int = 0,
    input_images: Iterable[bytes] | None = None,
) -> BetterGeminiRequest:
    if not prompt or not isinstance(prompt, str):
        raise BetterGeminiConfigError("`prompt` must be a non-empty string.")
    if not model or not isinstance(model, str):
        raise BetterGeminiConfigError("`model` must be a non-empty string.")

    modalities = tuple(dict.fromkeys(m.strip().upper() for m in response_modalities.split("+") if m.strip()))
    if not modalities:
        raise BetterGeminiConfigError("`response_modalities` must include at least one modality.")
    unsupported_modalities = tuple(modality for modality in modalities if modality not in SUPPORTED_RESPONSE_MODALITIES)
    if unsupported_modalities:
        raise BetterGeminiConfigError(
            "Unsupported response modality value(s): {}.".format(", ".join(repr(modality) for modality in unsupported_modalities))
        )

    ar = aspect_ratio or "auto"
    if ar not in SUPPORTED_ASPECT_RATIOS:
        raise BetterGeminiConfigError(f"Unsupported aspect ratio: {ar!r}")

    resolved_resolution = resolution or "auto"
    if resolved_resolution not in SUPPORTED_IMAGE_RESOLUTIONS:
        raise BetterGeminiConfigError(f"Unsupported image resolution: {resolved_resolution!r}")

    resolved_thinking_budget = thinking_budget if thinking_budget and thinking_budget > 0 else None
    if resolved_thinking_budget is None:
        resolved_thinking_budget = thinking_budget_from_difficulty(thinking_difficulty)

    image_width = width if width and width > 0 else None
    image_height = height if height and height > 0 else None
    if (image_width is None) != (image_height is None):
        raise BetterGeminiConfigError("`width` and `height` must be set together (both > 0), or both left as 0.")

    normalized_seed = normalize_seed(seed)
    resolved_input_images: list[bytes] = []
    if input_images is not None:
        for idx, image in enumerate(input_images):
            if image is None:
                continue
            if isinstance(image, memoryview):
                image = image.tobytes()
            elif isinstance(image, bytearray):
                image = bytes(image)
            if not isinstance(image, bytes):
                raise BetterGeminiConfigError(f"`input_images[{idx}]` must be bytes; got {type(image)!r}.")
            if not image:
                raise BetterGeminiConfigError(f"`input_images[{idx}]` is empty.")
            resolved_input_images.append(image)

    return BetterGeminiRequest(
        model=model.strip(),
        prompt=prompt,
        response_modalities=modalities,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_output_tokens=max_output_tokens,
        seed=normalized_seed,
        thinking_budget=resolved_thinking_budget,
        image_aspect_ratio=ar if ar != "auto" else None,
        image_resolution=resolved_resolution if resolved_resolution != "auto" else None,
        image_width=image_width,
        image_height=image_height,
        input_images=tuple(resolved_input_images),
    )


def max_dim_from_resolution(resolution: str | None) -> int | None:
    if not resolution or resolution == "auto":
        return None
    normalized = resolution.strip().upper()
    mapping = {
        "512": 512,
        "1K": 1024,
        "1.5K": 1536,
        "2K": 2048,
        "4K": 4096,
    }
    return mapping.get(normalized)


def resolution_mismatch_message(
    *,
    actual_width: int,
    actual_height: int,
    requested_resolution: str | None,
    requested_width: int | None,
    requested_height: int | None,
) -> str | None:
    if requested_width is not None and requested_height is not None:
        if actual_width == requested_width and actual_height == requested_height:
            return None
        return (
            f"Requested size {requested_width}x{requested_height}, but the model returned "
            f"{actual_width}x{actual_height}."
        )

    target_max_dim = max_dim_from_resolution(requested_resolution)
    if target_max_dim is None:
        return None

    actual_max_dim = max(actual_width, actual_height)
    if actual_max_dim == target_max_dim:
        return None
    return (
        f"Requested resolution {requested_resolution} (max dim {target_max_dim}), but the model returned "
        f"{actual_width}x{actual_height} (max dim {actual_max_dim})."
    )


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _iter_parts(response: Any) -> Iterable[Any]:
    candidates = _get_attr(response, "candidates")
    if not candidates:
        return []
    first_candidate = candidates[0]
    content = _get_attr(first_candidate, "content")
    parts = _get_attr(content, "parts")
    return parts or []


def _extract_inline_data(part: Any) -> tuple[str | None, Any | None]:
    inline = _get_attr(part, "inline_data", None)
    if inline is None:
        inline = _get_attr(part, "inlineData", None)
    if inline is None:
        return None, None

    mime_type = _get_attr(inline, "mime_type", None)
    if mime_type is None:
        mime_type = _get_attr(inline, "mimeType", None)
    data = _get_attr(inline, "data", None)
    return mime_type, data


def _decode_maybe_base64(data: Any) -> bytes | None:
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, memoryview):
        return data.tobytes()
    if not isinstance(data, str):
        return None

    s = data.strip()
    if s.startswith("data:") and ";base64," in s:
        s = s.split(";base64,", 1)[1]
    try:
        return base64.b64decode(s, validate=False)
    except Exception:
        logger.debug("Failed to base64-decode inline data payload.", exc_info=True)
        return None


def _stringify_reason(reason: Any) -> str | None:
    if reason is None:
        return None
    if isinstance(reason, str):
        return reason
    value = getattr(reason, "value", None)
    if isinstance(value, str):
        return value
    return str(reason)


_BLOCKING_FINISH_REASONS: frozenset[str] = frozenset(
    {
        "SAFETY",
        "IMAGE_SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
    }
)


def describe_response_block(response: Any) -> str | None:
    """
    Best-effort human-readable explanation when Gemini blocks generation.

    This inspects the GenerateContentResponse `prompt_feedback` (no candidates)
    and/or candidate `finish_reason`/safety ratings.
    """

    prompt_feedback = _get_attr(response, "prompt_feedback", None)
    if prompt_feedback is None:
        prompt_feedback = _get_attr(response, "promptFeedback", None)

    if prompt_feedback is not None:
        block_reason = _get_attr(prompt_feedback, "block_reason", None)
        if block_reason is None:
            block_reason = _get_attr(prompt_feedback, "blockReason", None)
        block_reason_message = _get_attr(prompt_feedback, "block_reason_message", None)
        if block_reason_message is None:
            block_reason_message = _get_attr(prompt_feedback, "blockReasonMessage", None)

        reason_str = _stringify_reason(block_reason)
        message_str = block_reason_message.strip() if isinstance(block_reason_message, str) and block_reason_message else None
        if reason_str and reason_str != "BLOCKED_REASON_UNSPECIFIED":
            if message_str:
                return f"Gemini blocked the request ({reason_str}): {message_str}"
            return f"Gemini blocked the request ({reason_str})."

    candidates = _get_attr(response, "candidates")
    if candidates:
        candidate = candidates[0]
        finish_reason = _get_attr(candidate, "finish_reason", None)
        if finish_reason is None:
            finish_reason = _get_attr(candidate, "finishReason", None)
        finish_message = _get_attr(candidate, "finish_message", None)
        if finish_message is None:
            finish_message = _get_attr(candidate, "finishMessage", None)

        finish_reason_str = _stringify_reason(finish_reason)
        finish_message_str = finish_message.strip() if isinstance(finish_message, str) and finish_message else None
        if finish_reason_str and finish_reason_str in _BLOCKING_FINISH_REASONS:
            if finish_message_str:
                return f"Gemini blocked generation ({finish_reason_str}): {finish_message_str}"
            return f"Gemini blocked generation ({finish_reason_str})."

        safety_ratings = _get_attr(candidate, "safety_ratings", None)
        if safety_ratings is None:
            safety_ratings = _get_attr(candidate, "safetyRatings", None)

        blocked_categories: list[str] = []
        for rating in safety_ratings or []:
            blocked = _get_attr(rating, "blocked", None)
            if blocked is not True:
                continue
            category = _stringify_reason(_get_attr(rating, "category", None)) or "unknown"
            probability = _stringify_reason(_get_attr(rating, "probability", None))
            if probability:
                blocked_categories.append(f"{category} ({probability})")
            else:
                blocked_categories.append(category)
        if blocked_categories:
            return f"Gemini safety filters blocked generation: {', '.join(blocked_categories)}."

    return None


def extract_text_and_images(response: Any) -> tuple[str, list[bytes]]:
    """
    Extract text and image bytes from a google-genai GenerateContent response.

    This is intentionally dependency-free (no PIL/torch) so it can be unit-tested
    without a full ComfyUI runtime.
    """
    texts: list[str] = []
    images: list[bytes] = []

    for part in _iter_parts(response):
        text = _get_attr(part, "text", None)
        if isinstance(text, str) and text:
            texts.append(text)

        mime_type, data = _extract_inline_data(part)
        if mime_type and mime_type.startswith("image/"):
            decoded = _decode_maybe_base64(data)
            if decoded:
                images.append(decoded)

    return "\n".join(texts).strip(), images
