from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

logger = logging.getLogger(__name__)


class BetterGrokError(RuntimeError):
    pass


class GrokHTTPError(BetterGrokError):
    """An xAI API request failed with a non-retryable HTTP status."""

    def __init__(self, message: str, *, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class GrokContentModerationError(GrokHTTPError):
    """xAI refused to return an image because it was rejected by content moderation."""


_MODERATION_MARKERS: tuple[str, ...] = ("content moderation", "moderation", "content policy")


def is_content_moderation_message(message: str | None) -> bool:
    """Whether an xAI error message describes a content-moderation rejection."""
    if not message:
        return False
    lowered = message.lower()
    return any(marker in lowered for marker in _MODERATION_MARKERS)


class BetterGrokConfigError(ValueError):
    pass


# Mirrors the `aspect_ratio` enum of xAI's /v1/images/generations and /v1/images/edits.
SUPPORTED_ASPECT_RATIOS: tuple[str, ...] = (
    "auto",
    "1:1",
    "16:9",
    "9:16",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "2:1",
    "1:2",
    "19.5:9",
    "9:19.5",
    "20:9",
    "9:20",
    "21:9",
    "5:2",
)

SUPPORTED_IMAGE_RESOLUTIONS: tuple[str, ...] = (
    "auto",
    "1k",
    "1.5k",
    "2k",
)

SUPPORTED_IMAGE_URL_SCHEMES: tuple[str, ...] = ("http://", "https://", "data:image/")

MAX_EDIT_IMAGES = 5
MAX_IMAGES_PER_REQUEST = 10
SUPPORTED_RESPONSE_MODALITIES: frozenset[str] = frozenset({"IMAGE", "TEXT"})
SUPPORTED_REASONING_EFFORTS: frozenset[str] = frozenset({"none", "low", "medium", "high"})


@dataclass(frozen=True)
class BetterGrokRequest:
    model: str
    prompt: str
    response_modalities: tuple[str, ...] = ("IMAGE",)
    reasoning_effort: str = "none"
    aspect_ratio: str | None = None
    resolution: str | None = None
    n: int = 1
    input_images: tuple[bytes, ...] = ()
    input_image_urls: tuple[str, ...] = ()

    @property
    def input_image_count(self) -> int:
        return len(self.input_images) + len(self.input_image_urls)


def parse_image_urls(image_urls: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse newline-separated (or iterable) image URLs, ignoring blanks and `#` comments."""
    if image_urls is None:
        return ()
    raw_lines = image_urls.splitlines() if isinstance(image_urls, str) else list(image_urls)
    urls: list[str] = []
    for raw in raw_lines:
        if not isinstance(raw, str):
            raise BetterGrokConfigError(f"Image URLs must be strings; got {type(raw)!r}.")
        url = raw.strip()
        if not url or url.startswith("#"):
            continue
        if not url.lower().startswith(SUPPORTED_IMAGE_URL_SCHEMES):
            raise BetterGrokConfigError(
                f"Unsupported image URL {url[:80]!r}; expected an http(s) URL or a data:image/ URI."
            )
        urls.append(url)
    return tuple(dict.fromkeys(urls))


def build_request(
    *,
    model: str,
    prompt: str,
    response_modalities: str = "IMAGE",
    reasoning_effort: str = "none",
    aspect_ratio: str = "auto",
    resolution: str = "auto",
    n: int = 1,
    input_images: Iterable[bytes] | None = None,
    input_image_urls: str | Iterable[str] | None = None,
) -> BetterGrokRequest:
    if not prompt or not isinstance(prompt, str):
        raise BetterGrokConfigError("`prompt` must be a non-empty string.")
    if not model or not isinstance(model, str):
        raise BetterGrokConfigError("`model` must be a non-empty string.")

    modalities = tuple(dict.fromkeys(m.strip().upper() for m in response_modalities.split("+") if m.strip()))
    if not modalities:
        raise BetterGrokConfigError("`response_modalities` must include at least one modality.")
    unsupported_modalities = tuple(modality for modality in modalities if modality not in SUPPORTED_RESPONSE_MODALITIES)
    if unsupported_modalities:
        raise BetterGrokConfigError(
            "Unsupported response modality value(s): {}.".format(
                ", ".join(repr(modality) for modality in unsupported_modalities)
            )
        )

    resolved_reasoning_effort = (reasoning_effort or "none").strip().lower()
    if resolved_reasoning_effort not in SUPPORTED_REASONING_EFFORTS:
        raise BetterGrokConfigError(f"Unsupported reasoning effort: {resolved_reasoning_effort!r}")

    resolved_aspect_ratio = (aspect_ratio or "auto").strip()
    if resolved_aspect_ratio not in SUPPORTED_ASPECT_RATIOS:
        raise BetterGrokConfigError(f"Unsupported aspect ratio: {resolved_aspect_ratio!r}")

    resolved_resolution = (resolution or "auto").strip().lower()
    if resolved_resolution not in SUPPORTED_IMAGE_RESOLUTIONS:
        raise BetterGrokConfigError(f"Unsupported resolution: {resolved_resolution!r}")

    if n < 1 or n > MAX_IMAGES_PER_REQUEST:
        raise BetterGrokConfigError(
            f"`n` must be between 1 and {MAX_IMAGES_PER_REQUEST}; got {n}."
        )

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
                raise BetterGrokConfigError(f"`input_images[{idx}]` must be bytes; got {type(image)!r}.")
            if not image:
                raise BetterGrokConfigError(f"`input_images[{idx}]` is empty.")
            resolved_input_images.append(image)

    resolved_input_image_urls = parse_image_urls(input_image_urls)
    total_inputs = len(resolved_input_images) + len(resolved_input_image_urls)
    if total_inputs > MAX_EDIT_IMAGES:
        raise BetterGrokConfigError(
            f"xAI image edits support up to {MAX_EDIT_IMAGES} input images; got {total_inputs}."
        )

    image_requested = "IMAGE" in modalities
    return BetterGrokRequest(
        model=model.strip(),
        prompt=prompt,
        response_modalities=modalities,
        reasoning_effort=resolved_reasoning_effort,
        aspect_ratio=resolved_aspect_ratio if image_requested and resolved_aspect_ratio != "auto" else None,
        resolution=resolved_resolution if image_requested and resolved_resolution != "auto" else None,
        n=n if image_requested else 1,
        input_images=tuple(resolved_input_images),
        input_image_urls=resolved_input_image_urls,
    )
