from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from .core import (
    BetterGeminiConfigError,
    build_request as build_gemini_request,
    max_dim_from_resolution,
    resolution_mismatch_message,
)
from .genai_client import (
    DEFAULT_MODEL as GEMINI_DEFAULT_MODEL,
    DEFAULT_MODELS as GEMINI_DEFAULT_MODELS,
    generate_image as generate_gemini_image,
    list_models_sync as list_gemini_models_sync,
)
from .grok_client import (
    DEFAULT_MODEL as GROK_DEFAULT_MODEL,
    DEFAULT_MODELS as GROK_DEFAULT_MODELS,
    OAUTH_CREDENTIAL_SCOPE as GROK_OAUTH_CREDENTIAL_SCOPE,
    IMAGE_TRANSPORTS as GROK_IMAGE_TRANSPORTS,
    generate_content as generate_grok_content,
    list_models_sync as list_grok_models_sync,
)
from .grok_core import (
    SUPPORTED_ASPECT_RATIOS as GROK_ASPECT_RATIOS,
    SUPPORTED_IMAGE_RESOLUTIONS as GROK_IMAGE_RESOLUTIONS,
    BetterGrokConfigError,
    BetterGrokRequest,
    GrokContentModerationError,
    build_request as build_grok_request,
)
from .grok_oauth import resolve_grok_credential
from .grok_oauth_routes import register_oauth_routes
from .openrouter_client import (
    DEFAULT_MODEL as OPENROUTER_DEFAULT_MODEL,
    DEFAULT_MODELS as OPENROUTER_DEFAULT_MODELS,
    generate_images as generate_openrouter_images,
    list_models_sync as list_openrouter_models_sync,
)
from .openrouter_core import (
    BetterOpenRouterConfigError,
    SUPPORTED_ASPECT_RATIOS as OPENROUTER_ASPECT_RATIOS,
    build_request as build_openrouter_request,
)
from .output_cache import load_cached_output, request_cache_key, store_cached_output

logger = logging.getLogger(__name__)
_warned_gemini_model_listing = False
_warned_grok_model_listing = False
_warned_openrouter_model_listing = False


def _model_dropdown_options() -> list[str]:
    global _warned_gemini_model_listing
    try:
        models = list_gemini_models_sync(api_key=None)
    except Exception as e:
        if not _warned_gemini_model_listing:
            logger.warning("Unable to list Gemini models for dropdown; falling back to bundled defaults. %s", e)
            _warned_gemini_model_listing = True
        else:
            logger.debug("Unable to list Gemini models for dropdown; using bundled defaults.", exc_info=True)
        return list(GEMINI_DEFAULT_MODELS)

    if not models:
        if not _warned_gemini_model_listing:
            logger.warning("Gemini models.list returned no models; falling back to bundled defaults.")
            _warned_gemini_model_listing = True
        return list(GEMINI_DEFAULT_MODELS)

    return list(dict.fromkeys([*GEMINI_DEFAULT_MODELS, *models]))


def _grok_credential_scope(credential: str | None, *, api_key: str) -> str | None:
    """Group rotating xAI OAuth access tokens under one scope; API keys use their own hash."""
    if not credential:
        return None
    if credential == api_key.strip() or credential == os.environ.get("XAI_API_KEY"):
        return None
    return GROK_OAUTH_CREDENTIAL_SCOPE


def _grok_model_dropdown_options() -> list[str]:
    global _warned_grok_model_listing
    try:
        models = list_grok_models_sync(api_key=None)
    except Exception as e:
        if not _warned_grok_model_listing:
            logger.warning("Unable to list xAI models for dropdown; falling back to bundled defaults. %s", e)
            _warned_grok_model_listing = True
        else:
            logger.debug("Unable to list xAI models for dropdown; using bundled defaults.", exc_info=True)
        return list(GROK_DEFAULT_MODELS)

    if not models:
        if not _warned_grok_model_listing:
            logger.warning("xAI model listing returned no models; falling back to bundled defaults.")
            _warned_grok_model_listing = True
        return list(GROK_DEFAULT_MODELS)

    return list(dict.fromkeys([*GROK_DEFAULT_MODELS, *models]))


def _openrouter_model_dropdown_options() -> list[str]:
    global _warned_openrouter_model_listing
    try:
        models = list_openrouter_models_sync(api_key=None)
    except Exception as e:
        if not _warned_openrouter_model_listing:
            logger.warning(
                "Unable to list OpenRouter image models for dropdown; falling back to bundled defaults. %s",
                e,
            )
            _warned_openrouter_model_listing = True
        else:
            logger.debug(
                "Unable to list OpenRouter image models for dropdown; using bundled defaults.",
                exc_info=True,
            )
        return list(OPENROUTER_DEFAULT_MODELS)

    if not models:
        if not _warned_openrouter_model_listing:
            logger.warning(
                "OpenRouter image model listing returned no models; falling back to bundled defaults."
            )
            _warned_openrouter_model_listing = True
        return list(OPENROUTER_DEFAULT_MODELS)

    return list(dict.fromkeys([*OPENROUTER_DEFAULT_MODELS, *models]))


def _placeholder_dimensions(
    *,
    requested_aspect_ratio: str | None,
    requested_resolution: str | None,
    requested_width: int | None,
    requested_height: int | None,
    empty_placeholder: bool = False,
) -> tuple[int, int]:
    if empty_placeholder:
        return 1, 1

    if requested_width is not None and requested_height is not None:
        return requested_width, requested_height

    max_dim = max_dim_from_resolution(requested_resolution) or 1024

    if requested_aspect_ratio and ":" in requested_aspect_ratio:
        try:
            width_ratio_str, height_ratio_str = requested_aspect_ratio.split(":", 1)
            width_ratio = float(width_ratio_str)
            height_ratio = float(height_ratio_str)
        except ValueError:
            width_ratio = 0
            height_ratio = 0

        if width_ratio > 0 and height_ratio > 0:
            if width_ratio >= height_ratio:
                width = max_dim
                height = max(1, int(round(max_dim * height_ratio / width_ratio)))
            else:
                height = max_dim
                width = max(1, int(round(max_dim * width_ratio / height_ratio)))
            return width, height

    return max_dim, max_dim


def _bytes_list_to_comfy_image(
    images: list[bytes],
    *,
    requested_aspect_ratio: str | None = None,
    requested_resolution: str | None = None,
    requested_width: int | None = None,
    requested_height: int | None = None,
    provider_label: str = "Model",
    empty_placeholder: bool = False,
):
    try:
        from io import BytesIO

        import numpy as np
        import torch
        from PIL import Image
    except Exception as e:
        raise RuntimeError(
            "Missing image deps (torch/numpy/Pillow). This node must run inside a ComfyUI environment."
        ) from e

    if not images:
        width, height = _placeholder_dimensions(
            requested_aspect_ratio=requested_aspect_ratio,
            requested_resolution=requested_resolution,
            requested_width=requested_width,
            requested_height=requested_height,
            empty_placeholder=empty_placeholder,
        )
        logger.warning("%s returned no images; emitting a blank placeholder %dx%d.", provider_label, width, height)
        return torch.zeros((1, height, width, 3), dtype=torch.float32)

    tensors = []
    for idx, img_bytes in enumerate(images):
        with Image.open(BytesIO(img_bytes)) as img:
            img = img.convert("RGB")
            w, h = img.size
            mismatch = resolution_mismatch_message(
                actual_width=w,
                actual_height=h,
                requested_resolution=requested_resolution,
                requested_width=requested_width,
                requested_height=requested_height,
            )
            if mismatch:
                logger.warning("%s output image %d: %s Output will not be resized.", provider_label, idx, mismatch)
            arr = np.array(img).astype("float32") / 255.0
            tensors.append(torch.from_numpy(arr).unsqueeze(0))
    return torch.cat(tensors, dim=0)


def _comfy_image_to_png_bytes(prompt_images: Any) -> list[bytes]:
    if prompt_images is None:
        return []
    try:
        from io import BytesIO

        import numpy as np
        import torch
        from PIL import Image
    except Exception as e:
        raise RuntimeError(
            "Missing image deps (torch/numpy/Pillow). This node must run inside a ComfyUI environment."
        ) from e

    if not isinstance(prompt_images, torch.Tensor):
        raise TypeError("`prompt_images` must be a ComfyUI IMAGE (torch.Tensor).")

    images = prompt_images.detach().cpu()
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4:
        raise ValueError("`prompt_images` must have shape [N,H,W,C] (or [H,W,C]).")

    channels = images.shape[-1]
    if channels not in (1, 3, 4):
        raise ValueError(f"`prompt_images` must have 1, 3, or 4 channels; got {channels}.")

    images = images.float().clamp(0.0, 1.0)
    pngs: list[bytes] = []
    for image in images:
        arr = image.numpy()
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[:, :, :3]

        rgb = (arr * 255.0).round().astype(np.uint8)
        pil = Image.fromarray(rgb, mode="RGB")
        buf = BytesIO()
        pil.save(buf, format="PNG")
        pngs.append(buf.getvalue())

    return pngs


async def _get_or_generate_output(
    *,
    cache_outputs: bool,
    provider: str,
    request: Any,
    extra_cache_data: dict[str, Any] | None,
    generate_fn: Any,
) -> tuple[str, list[bytes]]:
    if not cache_outputs:
        return await generate_fn()

    cache_key = request_cache_key(provider=provider, request=request, extra=extra_cache_data)
    cached = load_cached_output(cache_key)
    if cached is not None:
        return cached

    text, images = await generate_fn()
    store_cached_output(cache_key, text=text, images=images)
    return text, images


GROK_TOAST_EVENT = "better_gemini.toast"


def _expand_list_inputs(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Split list-valued node inputs into per-item kwargs, as ComfyUI does for list inputs.

    Shorter lists repeat their last value; empty lists are treated as absent inputs.
    """
    lists = {key: value if isinstance(value, list) else [value] for key, value in inputs.items()}
    lists = {key: value for key, value in lists.items() if value}
    count = max((len(value) for value in lists.values()), default=1)
    return [{key: value[min(index, len(value) - 1)] for key, value in lists.items()} for index in range(count)]


def _send_grok_toast(*, severity: str, summary: str, detail: str) -> None:
    """Ask the ComfyUI frontend (web/better_gemini_toast.js) to show a toast."""
    try:
        from server import PromptServer  # type: ignore
    except Exception as e:  # pragma: no cover - only available inside ComfyUI
        logger.debug("Cannot send toast outside ComfyUI: %s", e)
        return
    try:
        PromptServer.instance.send_sync(
            GROK_TOAST_EVENT,
            {"severity": severity, "summary": summary, "detail": detail},
        )
    except Exception as e:
        logger.warning("Failed to send Better Grok toast to the frontend: %s", e)


def _grok_moderation_fallback(request: BetterGrokRequest, prompt_images: Any) -> tuple[Any, str]:
    """Stand-in output for one list item whose Grok result was rejected by moderation.

    Edits pass the input image through unchanged; generations (and URL-only edits,
    which have no input tensor) get black images so downstream nodes still run.
    """
    import torch

    if "IMAGE" not in request.response_modalities:
        return (
            torch.zeros((1, 1, 1, 3), dtype=torch.float32),
            "Grok output was rejected by xAI content moderation.",
        )
    if request.input_image_count and isinstance(prompt_images, torch.Tensor):
        images = prompt_images.detach()
        if images.ndim == 3:
            images = images.unsqueeze(0)
        return (
            images,
            "Grok edit was rejected by xAI content moderation; passed the input image through unchanged.",
        )
    width, height = _placeholder_dimensions(
        requested_aspect_ratio=request.aspect_ratio,
        requested_resolution=request.resolution,
        requested_width=None,
        requested_height=None,
    )
    return (
        torch.zeros((request.n, height, width, 3), dtype=torch.float32),
        "Grok image was rejected by xAI content moderation; output black image(s) instead.",
    )


async def _run_grok_item(
    *,
    allow_moderation_fallback: bool,
    prompt: str,
    model: str,
    api_key: str = "",
    auth_mode: str = "auto",
    response_modalities: str = "IMAGE",
    reasoning_effort: str = "none",
    prompt_images: Any = None,
    aspect_ratio: str = "auto",
    resolution: str = "auto",
    n: int = 1,
    cache_outputs: bool = False,
    image_urls: str = "",
    deferred: bool = True,
    image_transport: str = "files_api",
) -> tuple[Any, str, bool]:
    """Run one Better Grok request. Returns ``(image_tensor, text, succeeded)``."""
    try:
        prompt_image_bytes = _comfy_image_to_png_bytes(prompt_images)
        request = build_grok_request(
            model=model,
            prompt=prompt,
            response_modalities=response_modalities,
            reasoning_effort=reasoning_effort,
            input_images=prompt_image_bytes,
            input_image_urls=image_urls,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            n=n,
        )
    except BetterGrokConfigError as e:
        raise ValueError(str(e)) from e

    resolved_credential = await resolve_grok_credential(
        api_key=api_key,
        auth_mode=auth_mode,
    )

    try:
        text, images = await _get_or_generate_output(
            cache_outputs=cache_outputs,
            provider="grok",
            request=request,
            extra_cache_data=None,
            generate_fn=lambda: generate_grok_content(
                api_key=resolved_credential,
                request=request,
                deferred=deferred,
                image_transport=image_transport,
                credential_scope=_grok_credential_scope(resolved_credential, api_key=api_key),
            ),
        )
    except GrokContentModerationError as e:
        if not allow_moderation_fallback:
            raise
        logger.warning("Grok list item rejected by content moderation; emitting fallback output: %s", e)
        image_tensor, text = _grok_moderation_fallback(request, prompt_images)
        return image_tensor, text, False

    image_tensor = _bytes_list_to_comfy_image(
        images,
        requested_aspect_ratio=request.aspect_ratio,
        requested_resolution=request.resolution,
        provider_label="Grok",
        empty_placeholder="IMAGE" not in request.response_modalities,
    )
    return image_tensor, text, True


async def _run_grok_list(inputs: dict[str, Any]) -> tuple[list[Any], list[str], list[bool]]:
    """Run every list item concurrently.

    Moderation rejections only degrade gracefully when more than one item is
    processed; any other error (or a lone moderated item) fails the node.
    """
    items = _expand_list_inputs(inputs)
    allow_fallback = len(items) > 1
    results = await asyncio.gather(
        *(_run_grok_item(allow_moderation_fallback=allow_fallback, **item) for item in items),
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result

    images = [result[0] for result in results]
    texts = [result[1] for result in results]
    statuses = [result[2] for result in results]
    moderated = statuses.count(False)
    if moderated:
        _send_grok_toast(
            severity="warn",
            summary="Better Grok: content moderation",
            detail=(
                f"{moderated} of {len(items)} Grok request(s) were rejected by xAI content moderation. "
                "Edits passed their input image through and generations output black images; "
                "the node's status output is False for those items."
            ),
        )
    return images, texts, statuses


try:
    from comfy_api.latest import IO, ComfyExtension  # type: ignore
    from typing_extensions import override
except Exception as e:  # pragma: no cover
    IO = None  # type: ignore
    ComfyExtension = object  # type: ignore

    def override(fn):  # type: ignore
        return fn

    logger.debug("ComfyUI runtime not available: %s", e)


if IO is not None:

    class BetterGemini(IO.ComfyNode):
        @classmethod
        def define_schema(cls):
            return IO.Schema(
                node_id="BetterGemini",
                display_name="Better Gemini",
                category="api node/image/BetterGemini",
                description="Generate images or text with Google Gemini using the official `google-genai` Python SDK.",
                not_idempotent=True,
                inputs=[
                    IO.String.Input(
                        "prompt",
                        multiline=True,
                        default="",
                        tooltip="Text prompt for image or text generation.",
                    ),
                    IO.Combo.Input(
                        "model",
                        options=_model_dropdown_options(),
                        default=GEMINI_DEFAULT_MODEL,
                        tooltip="Gemini model name (populated via models.list; requires API key).",
                    ),
                    IO.String.Input(
                        "api_key",
                        optional=True,
                        default="",
                        tooltip="Optional. If empty, uses env var GOOGLE_API_KEY (or GEMINI_API_KEY).",
                    ),
                    IO.Combo.Input(
                        "response_modalities",
                        options=["IMAGE", "IMAGE+TEXT", "TEXT"],
                        default="IMAGE+TEXT",
                        tooltip="Choose IMAGE-only output, IMAGE+TEXT for multimodal responses, or TEXT for text-only generation.",
                    ),
                    IO.Image.Input(
                        "prompt_images",
                        optional=True,
                        tooltip="Optional images to include with the prompt (reference / edit). Batched IMAGE tensors send multiple images.",
                    ),
                    IO.Combo.Input(
                        "aspect_ratio",
                        options=[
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
                        ],
                        default="auto",
                        tooltip="If 'auto', the model chooses. Otherwise requests a specific aspect ratio.",
                        optional=True,
                    ),
                    IO.Combo.Input(
                        "resolution",
                        options=["auto", "1K", "2K", "4K"],
                        default="auto",
                        tooltip="Requested output resolution (best-effort; may be ignored by the model). Logs a warning if the returned image size doesn't match.",
                        optional=True,
                    ),
                    IO.Int.Input(
                        "width",
                        default=0,
                        min=0,
                        max=8192,
                        step=64,
                        tooltip="Optional override. Set > 0 to request a specific width (must set height too).",
                        optional=True,
                    ),
                    IO.Int.Input(
                        "height",
                        default=0,
                        min=0,
                        max=8192,
                        step=64,
                        tooltip="Optional override. Set > 0 to request a specific height (must set width too).",
                        optional=True,
                    ),
                    IO.Float.Input(
                        "temperature",
                        default=0.9,
                        min=0.0,
                        max=2.0,
                        step=0.01,
                        tooltip="Sampling temperature (model-dependent).",
                        optional=True,
                    ),
                    IO.Float.Input(
                        "top_p",
                        default=0.95,
                        min=0.0,
                        max=1.0,
                        step=0.01,
                        tooltip="Nucleus sampling (model-dependent).",
                        optional=True,
                    ),
                    IO.Int.Input(
                        "top_k",
                        default=40,
                        min=0,
                        max=1000,
                        step=1,
                        tooltip="Top-K sampling (model-dependent).",
                        optional=True,
                    ),
                    IO.Int.Input(
                        "max_output_tokens",
                        default=8192,
                        min=1,
                        max=131072,
                        step=1,
                        tooltip="Max tokens for any text the model returns (model-dependent).",
                        optional=True,
                    ),
                    IO.Combo.Input(
                        "thinking_difficulty",
                        options=["auto", "low", "medium", "high"],
                        default="auto",
                        tooltip="Hint for how much 'thinking' budget to allow (model-dependent).",
                        optional=True,
                    ),
                    IO.Int.Input(
                        "thinking_budget",
                        default=0,
                        min=0,
                        max=131072,
                        step=256,
                        tooltip="Optional override. Set > 0 to request an explicit thinking budget.",
                        optional=True,
                    ),
                    IO.Int.Input(
                        "seed",
                        default=0,
                        min=0,
                        max=0xFFFFFFFFFFFFFFFF,
                        step=1,
                        control_after_generate=True,
                        tooltip="Best-effort seed for determinism (not guaranteed). Set 0 for 'unset'. Gemini requires int32; larger values are folded.",
                        optional=True,
                    ),
                    IO.String.Input(
                        "system_prompt",
                        multiline=True,
                        default="",
                        optional=True,
                        tooltip="Optional system prompt. If set, it will be prepended to your prompt.",
                    ),
                    IO.Boolean.Input(
                        "cache_outputs",
                        default=False,
                        optional=True,
                        tooltip="Cache model outputs under .cache and reuse them for identical Gemini requests.",
                    ),
                ],
                outputs=[
                    IO.Image.Output(),
                    IO.String.Output(),
                ],
            )

        @classmethod
        async def execute(
            cls,
            prompt: str,
            model: str,
            api_key: str = "",
            response_modalities: str = "IMAGE+TEXT",
            prompt_images: Any = None,
            aspect_ratio: str = "auto",
            resolution: str = "auto",
            width: int = 0,
            height: int = 0,
            temperature: float = 0.9,
            top_p: float = 0.95,
            top_k: int = 40,
            max_output_tokens: int = 8192,
            thinking_difficulty: str = "auto",
            thinking_budget: int = 0,
            seed: int = 0,
            system_prompt: str = "",
            cache_outputs: bool = False,
        ) -> Any:
            try:
                prompt_image_bytes = _comfy_image_to_png_bytes(prompt_images)
                request = build_gemini_request(
                    model=model,
                    prompt=prompt,
                    response_modalities=response_modalities,
                    input_images=prompt_image_bytes,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    width=width,
                    height=height,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_output_tokens=max_output_tokens,
                    thinking_difficulty=thinking_difficulty,
                    thinking_budget=thinking_budget,
                    seed=seed,
                )
            except BetterGeminiConfigError as e:
                raise ValueError(str(e)) from e

            text, images = await _get_or_generate_output(
                cache_outputs=cache_outputs,
                provider="gemini",
                request=request,
                extra_cache_data={"system_prompt": system_prompt or ""},
                generate_fn=lambda: generate_gemini_image(
                    api_key=(api_key.strip() or None),
                    request=request,
                    system_prompt=system_prompt or "",
                ),
            )
            image_tensor = _bytes_list_to_comfy_image(
                images,
                requested_aspect_ratio=request.image_aspect_ratio,
                requested_resolution=request.image_resolution,
                requested_width=request.image_width,
                requested_height=request.image_height,
                provider_label="Gemini",
                empty_placeholder="IMAGE" not in request.response_modalities,
            )
            return IO.NodeOutput(image_tensor, text)


    class BetterGrok(IO.ComfyNode):
        @classmethod
        def define_schema(cls):
            return IO.Schema(
                node_id="BetterGrok",
                display_name="Better Grok",
                category="api node/image/BetterGrok",
                description=(
                    "Generate or edit images, or generate text, with xAI Grok. Image edits use xAI's native "
                    "/images/edits API; deferred mode and Files API caching keep large parallel batches cheap."
                ),
                not_idempotent=True,
                # Receive whole lists so a batch can run concurrently and survive
                # individual content-moderation rejections.
                is_input_list=True,
                inputs=[
                    IO.String.Input(
                        "prompt",
                        multiline=True,
                        default="",
                        tooltip="Text prompt for image generation or image editing.",
                    ),
                    IO.Combo.Input(
                        "model",
                        options=_grok_model_dropdown_options(),
                        default=GROK_DEFAULT_MODEL,
                        tooltip="xAI model name. The dropdown merges image and language models when XAI_API_KEY is available.",
                    ),
                    IO.String.Input(
                        "api_key",
                        optional=True,
                        default="",
                        tooltip="Optional. Auto mode prefers this key, then a saved xAI OAuth login, then XAI_API_KEY.",
                    ),
                    IO.Combo.Input(
                        "auth_mode",
                        options=["auto", "oauth", "api_key"],
                        default="auto",
                        optional=True,
                        tooltip="Auto preserves API-key compatibility and uses OAuth when logged in. OAuth requires the Login button in the node header.",
                    ),
                    IO.Combo.Input(
                        "response_modalities",
                        options=["IMAGE", "IMAGE+TEXT", "TEXT"],
                        default="IMAGE",
                        tooltip="Choose IMAGE output for Grok image generation, IMAGE+TEXT to keep image generation plus node notes, or TEXT to call Grok responses and return the result through STRING.",
                    ),
                    IO.Combo.Input(
                        "reasoning_effort",
                        options=["none", "low", "medium", "high"],
                        default="none",
                        tooltip="Reasoning effort for Grok text requests. Image generation ignores this setting.",
                        optional=True,
                    ),
                    IO.Image.Input(
                        "prompt_images",
                        optional=True,
                        tooltip=(
                            "Optional images to edit or use as references. IMAGE modes send them to xAI's native "
                            "edits API (refer to them as <IMAGE_0>, <IMAGE_1>, ... in the prompt); TEXT mode sends "
                            "them as chat image inputs."
                        ),
                    ),
                    IO.Combo.Input(
                        "aspect_ratio",
                        options=list(GROK_ASPECT_RATIOS),
                        default="auto",
                        tooltip="If 'auto', xAI chooses. Otherwise requests a specific aspect ratio supported by Grok image generation.",
                        optional=True,
                    ),
                    IO.Combo.Input(
                        "resolution",
                        options=list(GROK_IMAGE_RESOLUTIONS),
                        default="auto",
                        tooltip="Requested output resolution (best-effort). Logs a warning if the returned image size doesn't match.",
                        optional=True,
                    ),
                    IO.Int.Input(
                        "n",
                        default=1,
                        min=1,
                        max=10,
                        step=1,
                        tooltip="Number of output images to request. xAI documents a maximum of 10 images per request.",
                        optional=True,
                    ),
                    IO.Boolean.Input(
                        "cache_outputs",
                        default=False,
                        optional=True,
                        tooltip="Cache model outputs under .cache and reuse them for identical Grok requests.",
                    ),
                    IO.Boolean.Input(
                        "deferred",
                        default=True,
                        optional=True,
                        tooltip=(
                            "IMAGE modes: submit with xAI deferred mode and poll for the result instead of holding "
                            "a connection open. Lets large batches run in parallel without tying up threads. "
                            "Does not appear to work with xAI OAuth logins: xAI accepts the job but never returns "
                            "the result, so the node falls back to a synchronous request (the first image may be "
                            "billed twice). Turn this off when using OAuth."
                        ),
                    ),
                    IO.Combo.Input(
                        "image_transport",
                        options=list(GROK_IMAGE_TRANSPORTS),
                        default="files_api",
                        optional=True,
                        tooltip=(
                            "IMAGE modes: 'files_api' uploads each prompt image to the xAI Files API once and reuses "
                            "its file id for identical images later (falls back to inline if unavailable). "
                            "'inline' sends base64 every time."
                        ),
                    ),
                    # New inputs go last: saved workflows restore widget values by position.
                    IO.String.Input(
                        "image_urls",
                        multiline=True,
                        default="",
                        optional=True,
                        tooltip=(
                            "Optional public image URLs (or data:image/ URIs) to edit, one per line. They are "
                            "numbered after any prompt_images. Up to 5 input images in total."
                        ),
                    ),
                ],
                outputs=[
                    IO.Image.Output(is_output_list=True),
                    IO.String.Output(is_output_list=True),
                    IO.Boolean.Output(
                        display_name="status",
                        is_output_list=True,
                        tooltip=(
                            "True when the Grok request succeeded. False for list items rejected by xAI content "
                            "moderation (only when more than one item runs; a lone item raises an error instead)."
                        ),
                    ),
                ],
            )

        @classmethod
        async def execute(cls, **inputs: Any) -> Any:
            images, texts, statuses = await _run_grok_list(inputs)
            return IO.NodeOutput(images, texts, statuses)


    class BetterOpenRouter(IO.ComfyNode):
        @classmethod
        def define_schema(cls):
            return IO.Schema(
                node_id="BetterOpenRouter",
                display_name="Better OpenRouter",
                category="api node/image/BetterOpenRouter",
                description=(
                    "Generate or edit images through OpenRouter's dedicated image API."
                ),
                not_idempotent=True,
                inputs=[
                    IO.String.Input(
                        "prompt",
                        multiline=True,
                        default="",
                        tooltip="Text prompt for image generation or reference-guided editing.",
                    ),
                    IO.Combo.Input(
                        "model",
                        options=_openrouter_model_dropdown_options(),
                        default=OPENROUTER_DEFAULT_MODEL,
                        tooltip=(
                            "OpenRouter image model slug. The dropdown is populated from "
                            "OpenRouter's dedicated image-model discovery API."
                        ),
                    ),
                    IO.String.Input(
                        "api_key",
                        optional=True,
                        default="",
                        tooltip="Optional. If empty, uses env var OPENROUTER_API_KEY.",
                    ),
                    IO.Image.Input(
                        "prompt_images",
                        optional=True,
                        tooltip=(
                            "Optional reference images for image-to-image generation. The number "
                            "accepted depends on the selected model."
                        ),
                    ),
                    IO.Combo.Input(
                        "aspect_ratio",
                        options=list(OPENROUTER_ASPECT_RATIOS),
                        default="auto",
                        tooltip=(
                            "Requested aspect ratio. Supported values depend on the selected model; "
                            "explicit width and height take precedence."
                        ),
                        optional=True,
                    ),
                    IO.Combo.Input(
                        "resolution",
                        options=["auto", "512", "1K", "2K", "4K"],
                        default="auto",
                        tooltip=(
                            "Requested resolution tier. Supported tiers depend on the selected model; "
                            "explicit width and height take precedence."
                        ),
                        optional=True,
                    ),
                    IO.Int.Input(
                        "width",
                        default=0,
                        min=0,
                        max=8192,
                        step=64,
                        tooltip=(
                            "Optional explicit output width. Set height too; this is sent as the "
                            "OpenRouter size parameter."
                        ),
                        optional=True,
                    ),
                    IO.Int.Input(
                        "height",
                        default=0,
                        min=0,
                        max=8192,
                        step=64,
                        tooltip=(
                            "Optional explicit output height. Set width too; this is sent as the "
                            "OpenRouter size parameter."
                        ),
                        optional=True,
                    ),
                    IO.Combo.Input(
                        "quality",
                        options=["auto", "low", "medium", "high"],
                        default="auto",
                        tooltip="Requested image quality. Providers without this control may ignore it.",
                        optional=True,
                    ),
                    IO.Combo.Input(
                        "output_format",
                        options=["auto", "png", "jpeg", "webp"],
                        default="auto",
                        tooltip="Raster output format. SVG is not exposed because ComfyUI IMAGE is raster.",
                        optional=True,
                    ),
                    IO.Combo.Input(
                        "background",
                        options=["auto", "transparent", "opaque"],
                        default="auto",
                        tooltip=(
                            "Requested background behavior. Transparent output requires a model and "
                            "format that support alpha."
                        ),
                        optional=True,
                    ),
                    IO.Int.Input(
                        "output_compression",
                        default=-1,
                        min=-1,
                        max=100,
                        step=1,
                        tooltip=(
                            "JPEG/WebP compression from 0 to 100. Use -1 to leave it unset; PNG ignores it."
                        ),
                        optional=True,
                    ),
                    IO.Int.Input(
                        "n",
                        default=1,
                        min=1,
                        max=10,
                        step=1,
                        tooltip=(
                            "Number of images to request (up to 10). Individual models may allow fewer."
                        ),
                        optional=True,
                    ),
                    IO.Int.Input(
                        "seed",
                        default=0,
                        min=0,
                        max=0xFFFFFFFFFFFFFFFF,
                        step=1,
                        control_after_generate=True,
                        tooltip=(
                            "Best-effort seed where the selected model supports it. Set 0 for unset."
                        ),
                        optional=True,
                    ),
                    IO.Boolean.Input(
                        "cache_outputs",
                        default=False,
                        optional=True,
                        tooltip=(
                            "Cache model outputs under .cache and reuse them for identical OpenRouter requests."
                        ),
                    ),
                ],
                outputs=[
                    IO.Image.Output(),
                    IO.String.Output(),
                ],
            )

        @classmethod
        async def execute(
            cls,
            prompt: str,
            model: str,
            api_key: str = "",
            prompt_images: Any = None,
            aspect_ratio: str = "auto",
            resolution: str = "auto",
            width: int = 0,
            height: int = 0,
            quality: str = "auto",
            output_format: str = "auto",
            background: str = "auto",
            output_compression: int = -1,
            n: int = 1,
            seed: int = 0,
            cache_outputs: bool = False,
        ) -> Any:
            try:
                prompt_image_bytes = _comfy_image_to_png_bytes(prompt_images)
                request = build_openrouter_request(
                    model=model,
                    prompt=prompt,
                    input_images=prompt_image_bytes,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    width=width,
                    height=height,
                    quality=quality,
                    output_format=output_format,
                    background=background,
                    output_compression=output_compression,
                    n=n,
                    seed=seed,
                )
            except BetterOpenRouterConfigError as e:
                raise ValueError(str(e)) from e

            text, images = await _get_or_generate_output(
                cache_outputs=cache_outputs,
                provider="openrouter",
                request=request,
                extra_cache_data=None,
                generate_fn=lambda: generate_openrouter_images(
                    api_key=(api_key.strip() or None),
                    request=request,
                ),
            )
            image_tensor = _bytes_list_to_comfy_image(
                images,
                requested_aspect_ratio=request.aspect_ratio,
                requested_resolution=request.resolution,
                requested_width=request.image_width,
                requested_height=request.image_height,
                provider_label="OpenRouter",
            )
            return IO.NodeOutput(image_tensor, text)


    class BetterGeminiExtension(ComfyExtension):
        @override
        async def get_node_list(self):
            return [BetterGemini, BetterGrok, BetterOpenRouter]


async def comfy_entrypoint():  # pragma: no cover
    if IO is None:
        raise RuntimeError("BetterGemini: ComfyUI V3 runtime not available (missing `comfy_api.latest`).")
    register_oauth_routes()
    return BetterGeminiExtension()
