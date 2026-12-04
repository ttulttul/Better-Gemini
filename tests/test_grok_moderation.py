import asyncio
import importlib.util
import io
import unittest
from unittest import mock
from urllib.error import HTTPError

from better_gemini import extension, grok_client
from better_gemini.grok_client import _await_deferred_result, _request_json_once
from better_gemini.grok_core import (
    BetterGrokRequest,
    GrokContentModerationError,
    GrokHTTPError,
    is_content_moderation_message,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
MODERATION_MESSAGE = "Generated image rejected by content moderation."


def _http_error(code: int, body: bytes) -> HTTPError:
    return HTTPError(
        url="https://api.x.ai/v1/images/edits",
        code=code,
        msg="error",
        hdrs={},
        fp=io.BytesIO(body),
    )


class ModerationDetectionTests(unittest.TestCase):
    def test_message_detection(self):
        self.assertTrue(is_content_moderation_message(MODERATION_MESSAGE))
        self.assertTrue(is_content_moderation_message("Request violates our content policy"))
        self.assertFalse(is_content_moderation_message("Invalid aspect ratio"))
        self.assertFalse(is_content_moderation_message(None))

    def test_http_400_moderation_raises_moderation_error(self):
        error = _http_error(400, b'{"code":"Client specified an invalid argument","error":"' + MODERATION_MESSAGE.encode() + b'"}')
        with mock.patch("better_gemini.grok_client.urlopen", side_effect=error):
            with self.assertRaises(GrokContentModerationError) as raised:
                _request_json_once(method="POST", path="/images/edits", api_key="k", payload={})
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("content moderation", str(raised.exception))

    def test_other_http_400_is_not_moderation(self):
        error = _http_error(400, b'{"error":"Invalid aspect ratio"}')
        with mock.patch("better_gemini.grok_client.urlopen", side_effect=error):
            with self.assertRaises(GrokHTTPError) as raised:
                _request_json_once(method="POST", path="/images/edits", api_key="k", payload={})
        self.assertNotIsInstance(raised.exception, GrokContentModerationError)

    def test_deferred_failure_from_moderation_raises_moderation_error(self):
        response = {"status": "failed", "error": {"code": "permission_denied", "message": MODERATION_MESSAGE}}
        with mock.patch.object(grok_client, "_request_json", return_value=response):
            with self.assertRaises(GrokContentModerationError):
                asyncio.run(
                    _await_deferred_result(api_key="k", request_id="r", timeout_s=5, poll_initial_s=0, poll_max_s=0)
                )


class ExpandListInputsTests(unittest.TestCase):
    def test_broadcasts_shorter_lists_like_comfyui(self):
        items = extension._expand_list_inputs({"prompt": ["a", "b", "c"], "model": ["m"], "n": [1, 2]})
        self.assertEqual(
            items,
            [
                {"prompt": "a", "model": "m", "n": 1},
                {"prompt": "b", "model": "m", "n": 2},
                {"prompt": "c", "model": "m", "n": 2},
            ],
        )

    def test_empty_lists_are_dropped_and_single_values_allowed(self):
        self.assertEqual(
            extension._expand_list_inputs({"prompt": ["a"], "prompt_images": [], "model": "m"}),
            [{"prompt": "a", "model": "m"}],
        )


class RunGrokListTests(unittest.TestCase):
    def _run(self, inputs, fake_item):
        with mock.patch.object(extension, "_run_grok_item", new=fake_item), mock.patch.object(
            extension, "_send_grok_toast"
        ) as toast:
            result = asyncio.run(extension._run_grok_list(inputs))
        return result, toast

    def test_single_item_disallows_fallback(self):
        seen = []

        async def fake_item(*, allow_moderation_fallback, **item):
            seen.append(allow_moderation_fallback)
            return "img", "ok", True

        (images, texts, statuses), toast = self._run({"prompt": ["a"], "model": ["m"]}, fake_item)
        self.assertEqual((images, texts, statuses), (["img"], ["ok"], [True]))
        self.assertEqual(seen, [False])
        toast.assert_not_called()

    def test_batch_keeps_successes_reports_status_and_toasts(self):
        async def fake_item(*, allow_moderation_fallback, prompt, **item):
            self.assertTrue(allow_moderation_fallback)
            if prompt == "bad":
                return f"fallback-{prompt}", "moderated", False
            return f"img-{prompt}", "ok", True

        (images, texts, statuses), toast = self._run(
            {"prompt": ["a", "bad", "c"], "model": ["m"]}, fake_item
        )
        self.assertEqual(images, ["img-a", "fallback-bad", "img-c"])
        self.assertEqual(statuses, [True, False, True])
        toast.assert_called_once()
        self.assertIn("1 of 3", toast.call_args.kwargs["detail"])
        self.assertEqual(toast.call_args.kwargs["severity"], "warn")

    def test_batch_runs_items_concurrently(self):
        active = {"now": 0, "peak": 0}

        async def fake_item(*, allow_moderation_fallback, **item):
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
            await asyncio.sleep(0.01)
            active["now"] -= 1
            return "img", "ok", True

        self._run({"prompt": ["a", "b", "c", "d"], "model": ["m"]}, fake_item)
        self.assertEqual(active["peak"], 4)

    def test_non_moderation_error_still_fails_the_node(self):
        async def fake_item(*, allow_moderation_fallback, prompt, **item):
            if prompt == "boom":
                raise GrokHTTPError("server error", status_code=500)
            return "img", "ok", True

        with self.assertRaises(GrokHTTPError):
            self._run({"prompt": ["a", "boom"], "model": ["m"]}, fake_item)


@unittest.skipUnless(HAS_TORCH, "torch is required for ComfyUI image tensors")
class GrokItemModerationFallbackTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        patchers = [
            mock.patch.object(extension, "resolve_grok_credential", new=mock.AsyncMock(return_value="token")),
            mock.patch.object(
                extension,
                "generate_grok_content",
                new=mock.AsyncMock(side_effect=GrokContentModerationError(MODERATION_MESSAGE, status_code=400)),
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _item(self, **overrides):
        kwargs = {"prompt": "p", "model": "grok-imagine-image-2.0", "allow_moderation_fallback": True}
        kwargs.update(overrides)
        return asyncio.run(extension._run_grok_item(**kwargs))

    def test_moderated_edit_passes_input_image_through(self):
        source = self.torch.rand((1, 8, 12, 3))
        image, text, ok = self._item(prompt_images=source)
        self.assertFalse(ok)
        self.assertTrue(self.torch.equal(image, source))
        self.assertIn("passed the input image through", text)

    def test_moderated_generation_outputs_black_images_of_requested_shape(self):
        image, text, ok = self._item(aspect_ratio="16:9", resolution="1k", n=2)
        self.assertFalse(ok)
        self.assertEqual(tuple(image.shape), (2, 576, 1024, 3))
        self.assertEqual(float(image.abs().sum()), 0.0)
        self.assertIn("black image", text)

    def test_moderated_url_only_edit_outputs_black_image(self):
        image, _, ok = self._item(image_urls="https://example.com/a.png")
        self.assertFalse(ok)
        self.assertEqual(float(image.abs().sum()), 0.0)

    def test_lone_item_reraises_moderation_error(self):
        with self.assertRaises(GrokContentModerationError):
            self._item(allow_moderation_fallback=False)


if __name__ == "__main__":
    unittest.main()
