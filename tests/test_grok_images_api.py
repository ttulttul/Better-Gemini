import asyncio
import base64
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from better_gemini import grok_client
from better_gemini.grok_client import (
    _build_image_request,
    _build_text_input,
    _collect_response_images,
    _encode_multipart,
    _resolve_image_refs_sync,
    file_is_usable_sync,
    generate_content,
    generate_images_async,
    upload_file_sync,
)
from better_gemini.grok_core import (
    BetterGrokConfigError,
    BetterGrokError,
    BetterGrokRequest,
    GrokHTTPError,
    build_request,
    parse_image_urls,
)
from better_gemini.grok_files import GrokFileCache, configured_file_ttl_seconds


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class GrokCoreImageOptionsTests(unittest.TestCase):
    def test_new_aspect_ratios_and_resolution_are_accepted(self):
        for ratio in ("21:9", "5:2"):
            request = build_request(model="m", prompt="p", aspect_ratio=ratio)
            self.assertEqual(request.aspect_ratio, ratio)
        request = build_request(model="m", prompt="p", resolution="1.5K")
        self.assertEqual(request.resolution, "1.5k")

    def test_parse_image_urls_skips_blanks_comments_and_duplicates(self):
        urls = parse_image_urls(
            "https://a.example/x.png\n\n# comment\n  https://a.example/x.png \ndata:image/png;base64,AAAA"
        )
        self.assertEqual(urls, ("https://a.example/x.png", "data:image/png;base64,AAAA"))

    def test_parse_image_urls_rejects_unsupported_scheme(self):
        with self.assertRaises(BetterGrokConfigError):
            parse_image_urls("file:///etc/passwd")

    def test_build_request_counts_urls_toward_input_limit(self):
        with self.assertRaises(BetterGrokConfigError):
            build_request(
                model="m",
                prompt="p",
                input_images=[b"a", b"b", b"c"],
                input_image_urls="https://x/1.png\nhttps://x/2.png\nhttps://x/3.png",
            )
        request = build_request(model="m", prompt="p", input_images=[b"a"], input_image_urls="https://x/1.png")
        self.assertEqual(request.input_image_count, 2)


class GrokImagePayloadTests(unittest.TestCase):
    def test_deferred_payload_requests_url_format(self):
        request = BetterGrokRequest(model="grok-imagine-image-2.0", prompt="p")
        path, payload, mode = _build_image_request(request, deferred=True)
        self.assertEqual(path, "/images/generations")
        self.assertEqual(mode, "generation")
        self.assertTrue(payload["deferred"])
        self.assertEqual(payload["response_format"], "url")

    def test_non_deferred_payload_uses_b64(self):
        request = BetterGrokRequest(model="m", prompt="p")
        _, payload, _ = _build_image_request(request)
        self.assertNotIn("deferred", payload)
        self.assertEqual(payload["response_format"], "b64_json")

    def test_single_url_edit_matches_native_edit_shape(self):
        request = BetterGrokRequest(
            model="grok-imagine-image-2.0",
            prompt="oil painting",
            input_image_urls=("https://docs.x.ai/style-realistic.png",),
        )
        path, payload, mode = _build_image_request(request)
        self.assertEqual(path, "/images/edits")
        self.assertEqual(mode, "edit")
        self.assertEqual(payload["image"], {"type": "image_url", "url": "https://docs.x.ai/style-realistic.png"})
        self.assertNotIn("images", payload)

    def test_file_refs_precede_url_refs(self):
        request = BetterGrokRequest(
            model="m",
            prompt="<IMAGE_0> and <IMAGE_1>",
            input_images=(b"img",),
            input_image_urls=("https://x/1.png",),
        )
        _, payload, _ = _build_image_request(request, image_refs=[{"file_id": "file_1"}])
        self.assertEqual(
            payload["images"],
            [{"file_id": "file_1"}, {"type": "image_url", "url": "https://x/1.png"}],
        )

    def test_text_input_includes_image_urls(self):
        request = BetterGrokRequest(
            model="m",
            prompt="describe",
            response_modalities=("TEXT",),
            input_image_urls=("https://x/1.png",),
        )
        content = _build_text_input(request)[0]["content"]
        self.assertEqual(content[-1], {"type": "input_image", "image_url": "https://x/1.png"})


class GrokFilesApiTests(unittest.TestCase):
    def test_multipart_places_fields_before_file(self):
        body, content_type = _encode_multipart(
            fields=[("expires_after", "3600")],
            file_field="file",
            filename="a.png",
            file_bytes=b"\x89PNG",
            file_content_type="image/png",
        )
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        self.assertLess(body.index(b'name="expires_after"'), body.index(b'name="file"; filename="a.png"'))
        self.assertIn(b"Content-Type: image/png\r\n\r\n\x89PNG\r\n", body)
        boundary = content_type.split("boundary=", 1)[1].encode()
        self.assertTrue(body.endswith(b"--" + boundary + b"--\r\n"))

    def test_upload_file_sync_posts_multipart_in_files_bucket(self):
        with mock.patch.object(grok_client, "_request_json", return_value={"id": "file_1"}) as request_json:
            result = upload_file_sync(api_key="k", file_bytes=b"x", filename="a.png", expires_after_s=3600)
        self.assertEqual(result["id"], "file_1")
        kwargs = request_json.call_args.kwargs
        self.assertEqual((kwargs["method"], kwargs["path"]), ("POST", "/files"))
        self.assertEqual(kwargs["bucket"], grok_client.FILES_BUCKET)
        self.assertIn(b'name="expires_after"\r\n\r\n3600', kwargs["raw_body"])
        self.assertTrue(kwargs["content_type"].startswith("multipart/form-data"))

    def test_upload_file_sync_rejects_response_without_id(self):
        with mock.patch.object(grok_client, "_request_json", return_value={}), self.assertRaises(BetterGrokError):
            upload_file_sync(api_key="k", file_bytes=b"x", filename="a.png")

    def test_file_is_usable_sync_maps_404_to_false(self):
        error = GrokHTTPError("gone", status_code=404)
        with mock.patch.object(grok_client, "_request_json", side_effect=error):
            self.assertFalse(file_is_usable_sync(api_key="k", file_id="file_1"))

    def test_file_is_usable_sync_reraises_server_errors(self):
        error = GrokHTTPError("boom", status_code=500)
        with mock.patch.object(grok_client, "_request_json", side_effect=error), self.assertRaises(GrokHTTPError):
            file_is_usable_sync(api_key="k", file_id="file_1")

    def test_file_is_usable_sync_treats_past_expiry_as_unusable(self):
        with mock.patch.object(grok_client, "_request_json", return_value={"id": "f", "expires_at": 1}):
            self.assertFalse(file_is_usable_sync(api_key="k", file_id="f"))

    def test_configured_ttl_parses_and_clamps(self):
        with mock.patch.dict("os.environ", {"BETTER_GROK_FILE_TTL_SECONDS": "0"}):
            self.assertIsNone(configured_file_ttl_seconds())
        with mock.patch.dict("os.environ", {"BETTER_GROK_FILE_TTL_SECONDS": "60"}):
            self.assertEqual(configured_file_ttl_seconds(), 3600)
        with mock.patch.dict("os.environ", {"BETTER_GROK_FILE_TTL_SECONDS": "nope"}):
            self.assertEqual(configured_file_ttl_seconds(), 30 * 24 * 3600)


class GrokFileCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "grok_files.json"
        self.now = 1_000_000.0
        self.mono = 0.0

    def tearDown(self):
        self._tmp.cleanup()

    def _cache(self) -> GrokFileCache:
        return GrokFileCache(self.path, clock=lambda: self.now, monotonic=lambda: self.mono)

    def test_uploads_once_then_reuses_file_id(self):
        cache = self._cache()
        upload = mock.Mock(return_value={"id": "file_1", "expires_at": self.now + 86400})
        verify = mock.Mock(return_value=True)
        self.assertEqual(cache.get_or_upload(b"img", api_key="k", upload=upload, verify=verify), "file_1")
        self.assertEqual(cache.get_or_upload(b"img", api_key="k", upload=upload, verify=verify), "file_1")
        upload.assert_called_once()
        # Same credential, within the verify TTL: no GET needed.
        verify.assert_not_called()
        self.assertTrue(upload.call_args.args[1].startswith("better-grok-"))

    def test_persists_across_instances_and_verifies_for_new_credential(self):
        upload = mock.Mock(return_value={"id": "file_1", "expires_at": None})
        self._cache().get_or_upload(b"img", api_key="k1", upload=upload, verify=mock.Mock())
        stored = json.loads(self.path.read_text())
        self.assertEqual(next(iter(stored["files"].values()))["file_id"], "file_1")

        verify = mock.Mock(return_value=True)
        file_id = self._cache().get_or_upload(b"img", api_key="k2", upload=upload, verify=verify)
        self.assertEqual(file_id, "file_1")
        upload.assert_called_once()
        verify.assert_called_once_with("file_1")

    def test_reverifies_after_ttl_and_reuploads_when_unusable(self):
        cache = self._cache()
        upload = mock.Mock(side_effect=[{"id": "file_1"}, {"id": "file_2"}])
        cache.get_or_upload(b"img", api_key="k", upload=upload, verify=mock.Mock())
        self.mono += 3600
        verify = mock.Mock(return_value=False)
        self.assertEqual(cache.get_or_upload(b"img", api_key="k", upload=upload, verify=verify), "file_2")
        verify.assert_called_once_with("file_1")
        self.assertEqual(upload.call_count, 2)

    def test_expired_entry_is_not_reused(self):
        cache = self._cache()
        upload = mock.Mock(side_effect=[{"id": "file_1", "expires_at": self.now + 1800}, {"id": "file_2"}])
        cache.get_or_upload(b"img", api_key="k", upload=upload, verify=mock.Mock())
        # Within the one-hour safety margin of expiry, so a fresh upload is made.
        self.assertEqual(cache.get_or_upload(b"img", api_key="k", upload=upload, verify=mock.Mock()), "file_2")

    def test_different_content_gets_different_uploads(self):
        cache = self._cache()
        upload = mock.Mock(side_effect=[{"id": "file_a"}, {"id": "file_b"}])
        self.assertEqual(cache.get_or_upload(b"a", api_key="k", upload=upload, verify=mock.Mock()), "file_a")
        self.assertEqual(cache.get_or_upload(b"b", api_key="k", upload=upload, verify=mock.Mock()), "file_b")

    def test_invalidate_forgets_file(self):
        cache = self._cache()
        upload = mock.Mock(side_effect=[{"id": "file_1"}, {"id": "file_2"}])
        cache.get_or_upload(b"img", api_key="k", upload=upload, verify=mock.Mock())
        cache.invalidate("file_1")
        self.assertEqual(cache.get_or_upload(b"img", api_key="k", upload=upload, verify=mock.Mock()), "file_2")

    def test_concurrent_requests_for_same_image_upload_once(self):
        cache = self._cache()
        started = threading.Event()

        def slow_upload(data, filename):
            started.set()
            time.sleep(0.05)
            return {"id": "file_1"}

        upload = mock.Mock(side_effect=slow_upload)
        results: list[str] = []
        threads = [
            threading.Thread(
                target=lambda: results.append(
                    cache.get_or_upload(b"img", api_key="k", upload=upload, verify=mock.Mock(return_value=True))
                )
            )
            for _ in range(5)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results, ["file_1"] * 5)
        upload.assert_called_once()

    def test_corrupt_cache_file_is_ignored(self):
        self.path.write_text("{not json")
        upload = mock.Mock(return_value={"id": "file_1"})
        self.assertEqual(self._cache().get_or_upload(b"img", api_key="k", upload=upload, verify=mock.Mock()), "file_1")


class GrokImageRefResolutionTests(unittest.TestCase):
    def test_files_api_transport_uses_file_ids(self):
        request = BetterGrokRequest(model="m", prompt="p", input_images=(b"a", b"b"))
        with mock.patch.object(
            grok_client, "get_or_upload_image_file_id_sync", side_effect=["file_a", "file_b"]
        ):
            refs = _resolve_image_refs_sync(api_key="k", request=request, image_transport="files_api")
        self.assertEqual(refs, [{"file_id": "file_a"}, {"file_id": "file_b"}])

    def test_files_api_failure_falls_back_to_inline(self):
        request = BetterGrokRequest(model="m", prompt="p", input_images=(b"a",))
        with mock.patch.object(
            grok_client,
            "get_or_upload_image_file_id_sync",
            side_effect=GrokHTTPError("forbidden", status_code=403),
        ):
            refs = _resolve_image_refs_sync(api_key="k", request=request, image_transport="files_api")
        self.assertEqual(refs, [{"type": "image_url", "url": f"data:image/png;base64,{_b64(b'a')}"}])

    def test_inline_transport_skips_files_api(self):
        request = BetterGrokRequest(model="m", prompt="p", input_images=(b"a",))
        with mock.patch.object(grok_client, "get_or_upload_image_file_id_sync") as upload:
            refs = _resolve_image_refs_sync(api_key="k", request=request, image_transport="inline")
        upload.assert_not_called()
        self.assertEqual(refs[0]["type"], "image_url")

    def test_unknown_transport_is_rejected(self):
        request = BetterGrokRequest(model="m", prompt="p")
        with self.assertRaises(BetterGrokError):
            _resolve_image_refs_sync(api_key="k", request=request, image_transport="carrier-pigeon")


class GrokResponseImageTests(unittest.TestCase):
    def test_collects_b64_and_url_images(self):
        response = {"data": [{"b64_json": _b64(b"one")}, {"url": "https://imgen.x.ai/two.jpg"}]}
        with mock.patch.object(grok_client, "_download_image_sync", return_value=b"two") as download:
            images = _collect_response_images(response)
        self.assertEqual(images, [b"one", b"two"])
        download.assert_called_once()
        self.assertEqual(download.call_args.args[0], "https://imgen.x.ai/two.jpg")

    def test_download_supports_data_urls(self):
        self.assertEqual(grok_client._download_image_sync(f"data:image/png;base64,{_b64(b'x')}"), b"x")


class GrokDeferredGenerationTests(unittest.TestCase):
    def setUp(self):
        grok_client.deferred_support.clear()
        self.addCleanup(grok_client.deferred_support.clear)
        patcher_initial = mock.patch.object(grok_client, "DEFERRED_POLL_INITIAL_S", 0.0)
        patcher_max = mock.patch.object(grok_client, "DEFERRED_POLL_MAX_S", 0.0)
        patcher_initial.start()
        patcher_max.start()
        self.addCleanup(patcher_initial.stop)
        self.addCleanup(patcher_max.stop)

    def test_deferred_generation_submits_polls_and_downloads(self):
        calls: list[dict] = []
        responses = iter(
            [
                {"request_id": "req_1"},
                {"request_id": "req_1", "status": "pending"},
                {
                    "request_id": "req_1",
                    "status": "done",
                    "model": "grok-imagine-image-2.0",
                    "data": [{"url": "https://imgen.x.ai/a.jpg"}],
                },
            ]
        )

        def fake_request_json(**kwargs):
            calls.append(kwargs)
            return next(responses)

        request = BetterGrokRequest(model="grok-imagine-image-2.0", prompt="p", input_images=(b"a",))
        with mock.patch.object(grok_client, "_request_json", side_effect=fake_request_json), mock.patch.object(
            grok_client, "get_or_upload_image_file_id_sync", return_value="file_a"
        ), mock.patch.object(grok_client, "_download_image_sync", return_value=b"jpeg"):
            text, images = asyncio.run(generate_images_async(api_key="k", request=request))

        self.assertEqual(images, [b"jpeg"])
        self.assertIn("Grok edit returned 1 image(s)", text)
        post = calls[0]
        self.assertEqual((post["method"], post["path"]), ("POST", "/images/edits"))
        self.assertTrue(post["payload"]["deferred"])
        self.assertEqual(post["payload"]["image"], {"file_id": "file_a"})
        for poll in calls[1:]:
            self.assertEqual((poll["method"], poll["path"]), ("GET", "/images/req_1"))
            self.assertEqual(poll["bucket"], grok_client.DEFERRED_POLL_BUCKET)

    def test_deferred_failure_raises_with_error_detail(self):
        responses = iter(
            [
                {"request_id": "req_1"},
                {"request_id": "req_1", "status": "failed", "error": {"code": "invalid_argument", "message": "bad"}},
            ]
        )
        request = BetterGrokRequest(model="m", prompt="p")
        with mock.patch.object(grok_client, "_request_json", side_effect=lambda **_: next(responses)):
            with self.assertRaisesRegex(BetterGrokError, "invalid_argument: bad"):
                asyncio.run(generate_images_async(api_key="k", request=request))

    def test_deferred_timeout_raises(self):
        def fake_request_json(**kwargs):
            if kwargs["method"] == "POST":
                return {"request_id": "req_1"}
            return {"request_id": "req_1", "status": "pending"}

        request = BetterGrokRequest(model="m", prompt="p")
        with mock.patch.object(grok_client, "_request_json", side_effect=fake_request_json):
            with self.assertRaisesRegex(BetterGrokError, "did not finish"):
                asyncio.run(generate_images_async(api_key="k", request=request, deferred_timeout_s=0.01))

    def test_deferred_post_returning_data_immediately_is_used_directly(self):
        response = {"data": [{"b64_json": _b64(b"img")}]}
        request = BetterGrokRequest(model="m", prompt="p")
        with mock.patch.object(grok_client, "_request_json", return_value=response) as request_json:
            _, images = asyncio.run(generate_images_async(api_key="k", request=request))
        self.assertEqual(images, [b"img"])
        request_json.assert_called_once()

    def test_deferred_post_without_request_id_raises(self):
        request = BetterGrokRequest(model="m", prompt="p")
        with mock.patch.object(grok_client, "_request_json", return_value={"unexpected": True}):
            with self.assertRaisesRegex(BetterGrokError, "no request_id"):
                asyncio.run(generate_images_async(api_key="k", request=request))

    def test_generate_content_routes_image_requests_with_options(self):
        request = BetterGrokRequest(model="m", prompt="p")
        with mock.patch.object(
            grok_client, "generate_images_async", new=mock.AsyncMock(return_value=("ok", []))
        ) as generate:
            result = asyncio.run(
                generate_content(api_key="k", request=request, deferred=True, image_transport="files_api")
            )
        self.assertEqual(result, ("ok", []))
        self.assertTrue(generate.await_args.kwargs["deferred"])
        self.assertEqual(generate.await_args.kwargs["image_transport"], "files_api")

    def test_generate_content_inline_non_deferred_uses_sync_path(self):
        request = BetterGrokRequest(model="m", prompt="p")
        with mock.patch.object(grok_client, "generate_images_sync", return_value=("sync", [])) as sync:
            result = asyncio.run(generate_content(api_key="k", request=request))
        self.assertEqual(result, ("sync", []))
        sync.assert_called_once()

    def test_cancelling_while_polling_stops_cleanly(self):
        poll_started = threading.Event()

        def fake_request_json(**kwargs):
            if kwargs["method"] == "POST":
                return {"request_id": "req_1"}
            poll_started.set()
            return {"request_id": "req_1", "status": "pending"}

        async def run():
            with mock.patch.object(grok_client, "_request_json", side_effect=fake_request_json):
                task = asyncio.create_task(
                    generate_images_async(api_key="k", request=BetterGrokRequest(model="m", prompt="p"))
                )
                while not poll_started.is_set():
                    await asyncio.sleep(0.001)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        asyncio.run(run())


def _not_found():
    return GrokHTTPError("xAI API request failed (404)", status_code=404)


class GrokDeferredFallbackTests(unittest.TestCase):
    """Deferred results that 404 (seen with xAI OAuth bearers) fall back to sync requests."""

    def setUp(self):
        grok_client.deferred_support.clear()
        self.addCleanup(grok_client.deferred_support.clear)
        for name, value in (
            ("DEFERRED_POLL_INITIAL_S", 0.0),
            ("DEFERRED_POLL_MAX_S", 0.001),
            ("DEFERRED_NOT_FOUND_GRACE_S", 0.02),
        ):
            patcher = mock.patch.object(grok_client, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _fake_api(calls, *, poll_404=True):
        def fake_request_json(**kwargs):
            calls.append(kwargs)
            if kwargs["method"] == "POST":
                if kwargs["payload"].get("deferred"):
                    return {"request_id": f"req_{len(calls)}"}
                return {"data": [{"b64_json": _b64(b"sync")}]}
            if poll_404:
                raise _not_found()
            return {"status": "done", "data": [{"b64_json": _b64(b"deferred")}]}

        return fake_request_json

    def test_persistent_404_resubmits_synchronously_and_disables_deferred(self):
        calls: list[dict] = []
        request = BetterGrokRequest(model="m", prompt="p")
        with mock.patch.object(grok_client, "_request_json", side_effect=self._fake_api(calls)):
            text, images = asyncio.run(generate_images_async(api_key="k", request=request))
            self.assertEqual(images, [b"sync"])
            self.assertIn("regenerated synchronously", text)
            posts = [c for c in calls if c["method"] == "POST"]
            self.assertEqual([bool(c["payload"].get("deferred")) for c in posts], [True, False])
            self.assertEqual(posts[1]["payload"]["response_format"], "b64_json")

            # Same credential: straight to synchronous, no deferred submit.
            calls.clear()
            _, images = asyncio.run(generate_images_async(api_key="k", request=request))
        self.assertEqual(images, [b"sync"])
        self.assertEqual([c["method"] for c in calls], ["POST"])
        self.assertNotIn("deferred", calls[0]["payload"])

    def test_brief_404_then_result_is_tolerated(self):
        polls = {"n": 0}

        def fake_request_json(**kwargs):
            if kwargs["method"] == "POST":
                return {"request_id": "req_1"}
            polls["n"] += 1
            if polls["n"] == 1:
                raise _not_found()
            return {"status": "done", "data": [{"b64_json": _b64(b"deferred")}]}

        with mock.patch.object(grok_client, "DEFERRED_NOT_FOUND_GRACE_S", 60.0), mock.patch.object(
            grok_client, "_request_json", side_effect=fake_request_json
        ):
            _, images = asyncio.run(generate_images_async(api_key="k", request=BetterGrokRequest(model="m", prompt="p")))
        self.assertEqual(images, [b"deferred"])
        self.assertEqual(grok_client.deferred_support.state(grok_client._credential_scope("k")), "supported")

    def test_404_after_reachable_poll_is_a_real_error(self):
        responses = iter([{"request_id": "r"}, {"status": "pending"}])

        def fake_request_json(**kwargs):
            try:
                return next(responses)
            except StopIteration:
                raise _not_found()

        with mock.patch.object(grok_client, "_request_json", side_effect=fake_request_json):
            with self.assertRaises(GrokHTTPError):
                asyncio.run(generate_images_async(api_key="k", request=BetterGrokRequest(model="m", prompt="p")))

    def test_parallel_batch_only_probes_once_when_deferred_is_unreachable(self):
        calls: list[dict] = []
        request = BetterGrokRequest(model="m", prompt="p")

        async def run_batch():
            return await asyncio.gather(
                *(
                    generate_images_async(api_key=f"token-{i}", request=request, credential_scope="xai-oauth")
                    for i in range(6)
                )
            )

        with mock.patch.object(grok_client, "_request_json", side_effect=self._fake_api(calls)):
            results = asyncio.run(run_batch())
        self.assertEqual([images for _, images in results], [[b"sync"]] * 6)
        deferred_posts = [c for c in calls if c["method"] == "POST" and c["payload"].get("deferred")]
        sync_posts = [c for c in calls if c["method"] == "POST" and not c["payload"].get("deferred")]
        self.assertEqual(len(deferred_posts), 1)
        self.assertEqual(len(sync_posts), 6)

    def test_parallel_batch_runs_deferred_once_probe_succeeds(self):
        calls: list[dict] = []
        request = BetterGrokRequest(model="m", prompt="p")

        async def run_batch():
            return await asyncio.gather(*(generate_images_async(api_key="k", request=request) for _ in range(4)))

        with mock.patch.object(grok_client, "_request_json", side_effect=self._fake_api(calls, poll_404=False)):
            results = asyncio.run(run_batch())
        self.assertEqual([images for _, images in results], [[b"deferred"]] * 4)
        posts = [c for c in calls if c["method"] == "POST"]
        self.assertEqual(len(posts), 4)
        self.assertTrue(all(c["payload"].get("deferred") for c in posts))

    def test_failed_probe_releases_waiters_to_probe_again(self):
        attempts = {"n": 0}

        def fake_request_json(**kwargs):
            if kwargs["method"] == "POST":
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise BetterGrokError("transient")
                return {"request_id": "r"}
            return {"status": "done", "data": [{"b64_json": _b64(b"ok")}]}

        async def run_batch():
            return await asyncio.gather(
                *(generate_images_async(api_key="k", request=BetterGrokRequest(model="m", prompt="p")) for _ in range(3)),
                return_exceptions=True,
            )

        with mock.patch.object(grok_client, "_request_json", side_effect=fake_request_json):
            results = asyncio.run(run_batch())
        self.assertEqual(sum(isinstance(r, BetterGrokError) for r in results), 1)
        self.assertEqual(sum(isinstance(r, tuple) and r[1] == [b"ok"] for r in results), 2)


if __name__ == "__main__":
    unittest.main()
