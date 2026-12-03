"""Content-addressed cache of images uploaded to the xAI Files API.

Input images are hashed (SHA-256 of their bytes). The first time an image is
used it is uploaded with ``POST /v1/files`` and the returned ``file_id`` is
recorded in ``.cache/grok_files.json``. Later requests that use the same
image reference the ``file_id`` instead of re-sending the bytes.

A cached ``file_id`` is checked with ``GET /v1/files/{file_id}`` before it is
reused, once per credential per ``VERIFY_TTL_SECONDS``. This protects against
files deleted on the xAI side and against ids that belong to a different xAI
account (the endpoint returns 404 for both), so the cache is keyed only by
content and works across OAuth token rotation.

The HTTP calls are injected as callables so this module has no dependency on
``grok_client`` and can be tested without the network.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from .output_cache import CACHE_DIR

logger = logging.getLogger(__name__)

CACHE_FILENAME = "grok_files.json"
CACHE_VERSION = 1
DEFAULT_FILE_TTL_SECONDS = 30 * 24 * 60 * 60  # xAI maximum (30 days)
MIN_FILE_TTL_SECONDS = 60 * 60  # xAI minimum (1 hour)
MAX_FILE_TTL_SECONDS = DEFAULT_FILE_TTL_SECONDS
EXPIRY_SAFETY_MARGIN_SECONDS = 60 * 60
VERIFY_TTL_SECONDS = 10 * 60

UploadFn = Callable[[bytes, str], dict[str, Any]]
"""(image_bytes, filename) -> xAI file object (must contain ``id``)."""

VerifyFn = Callable[[str], bool]
"""(file_id) -> True if the file still exists and is usable by this credential."""


def configured_file_ttl_seconds() -> int | None:
    """TTL to request on upload, from ``BETTER_GROK_FILE_TTL_SECONDS``.

    ``0`` means "never expire" (the file stays in the xAI account until deleted).
    Other values are clamped to xAI's accepted range of 1 hour to 30 days.
    """
    raw_value = os.environ.get("BETTER_GROK_FILE_TTL_SECONDS")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_FILE_TTL_SECONDS
    try:
        value = int(raw_value)
    except ValueError:
        logger.warning(
            "Ignoring invalid BETTER_GROK_FILE_TTL_SECONDS=%r; using %d.",
            raw_value,
            DEFAULT_FILE_TTL_SECONDS,
        )
        return DEFAULT_FILE_TTL_SECONDS
    if value == 0:
        return None
    clamped = min(MAX_FILE_TTL_SECONDS, max(MIN_FILE_TTL_SECONDS, value))
    if clamped != value:
        logger.warning(
            "BETTER_GROK_FILE_TTL_SECONDS=%d is outside xAI's range; using %d.",
            value,
            clamped,
        )
    return clamped


def content_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _credential_scope(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


class GrokFileCache:
    """Thread-safe, file-backed map from image content digest to xAI file id."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = path
        self._clock = clock
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._digest_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._entries: dict[str, dict[str, Any]] | None = None
        self._verified: dict[tuple[str, str], float] = {}

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else CACHE_DIR / CACHE_FILENAME

    def get_or_upload(
        self,
        image_bytes: bytes,
        *,
        api_key: str,
        upload: UploadFn,
        verify: VerifyFn,
        mime_extension: str = "png",
    ) -> str:
        """Return a usable xAI file id for ``image_bytes``, uploading only on a miss."""
        digest = content_digest(image_bytes)
        scope = _credential_scope(api_key)

        # Serialise work per digest so a batch of parallel requests that share
        # an input image uploads it once rather than N times.
        with self._digest_lock(digest):
            entry = self._get_entry(digest)
            if entry is not None:
                file_id = entry["file_id"]
                if self._is_recently_verified(scope, file_id):
                    logger.debug("xAI file cache hit for %s -> %s (recently verified).", digest[:12], file_id)
                    return file_id
                if verify(file_id):
                    self._mark_verified(scope, file_id)
                    logger.info("xAI file cache hit for %s -> %s; skipping upload.", digest[:12], file_id)
                    return file_id
                logger.info(
                    "Cached xAI file %s for %s is no longer usable; re-uploading.",
                    file_id,
                    digest[:12],
                )
                self._delete_entry(digest)

            filename = f"better-grok-{digest[:24]}.{mime_extension}"
            logger.info("Uploading %d-byte image %s to the xAI Files API.", len(image_bytes), digest[:12])
            file_object = upload(image_bytes, filename)
            file_id = file_object.get("id") if isinstance(file_object, dict) else None
            if not isinstance(file_id, str) or not file_id:
                raise ValueError(f"xAI Files API upload returned no file id: {file_object!r}")

            expires_at = file_object.get("expires_at")
            self._put_entry(
                digest,
                {
                    "file_id": file_id,
                    "bytes": len(image_bytes),
                    "filename": filename,
                    "created_at": int(self._clock()),
                    "expires_at": expires_at if isinstance(expires_at, (int, float)) else None,
                },
            )
            self._mark_verified(scope, file_id)
            return file_id

    def invalidate(self, file_id: str) -> None:
        """Forget every entry that points at ``file_id``."""
        with self._lock:
            entries = self._load_locked()
            stale = [digest for digest, entry in entries.items() if entry.get("file_id") == file_id]
            for digest in stale:
                entries.pop(digest, None)
            self._verified = {key: value for key, value in self._verified.items() if key[1] != file_id}
            if stale:
                self._save_locked()
                logger.info("Invalidated cached xAI file %s.", file_id)

    def _digest_lock(self, digest: str) -> threading.Lock:
        with self._lock:
            return self._digest_locks[digest]

    def _get_entry(self, digest: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._load_locked().get(digest)
            if entry is None:
                return None
            expires_at = entry.get("expires_at")
            if isinstance(expires_at, (int, float)) and expires_at - EXPIRY_SAFETY_MARGIN_SECONDS <= self._clock():
                logger.debug("Cached xAI file %s has expired or is about to expire.", entry.get("file_id"))
                return None
            return dict(entry)

    def _put_entry(self, digest: str, entry: dict[str, Any]) -> None:
        with self._lock:
            self._load_locked()[digest] = entry
            self._prune_expired_locked()
            self._save_locked()

    def _delete_entry(self, digest: str) -> None:
        with self._lock:
            if self._load_locked().pop(digest, None) is not None:
                self._save_locked()

    def _is_recently_verified(self, scope: str, file_id: str) -> bool:
        with self._lock:
            verified_at = self._verified.get((scope, file_id))
            return verified_at is not None and self._monotonic() - verified_at < VERIFY_TTL_SECONDS

    def _mark_verified(self, scope: str, file_id: str) -> None:
        with self._lock:
            self._verified[(scope, file_id)] = self._monotonic()

    def _prune_expired_locked(self) -> None:
        entries = self._load_locked()
        now = self._clock()
        expired = [
            digest
            for digest, entry in entries.items()
            if isinstance(entry.get("expires_at"), (int, float)) and entry["expires_at"] <= now
        ]
        for digest in expired:
            entries.pop(digest, None)

    def _load_locked(self) -> dict[str, dict[str, Any]]:
        if self._entries is not None:
            return self._entries
        entries: dict[str, dict[str, Any]] = {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raw = None
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Ignoring unreadable xAI file cache at %s: %s", self.path, e)
            raw = None
        if isinstance(raw, dict) and raw.get("version") == CACHE_VERSION and isinstance(raw.get("files"), dict):
            for digest, entry in raw["files"].items():
                if isinstance(entry, dict) and isinstance(entry.get("file_id"), str):
                    entries[digest] = entry
        self._entries = entries
        return entries

    def _save_locked(self) -> None:
        path = self.path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp_path.write_text(
                json.dumps({"version": CACHE_VERSION, "files": self._entries or {}}, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, path)
        except OSError as e:
            # The in-memory map still works for this process; only persistence is lost.
            logger.warning("Could not persist xAI file cache to %s: %s", path, e)


grok_file_cache = GrokFileCache()
