"""
Supabase Logger
===============
All async Supabase I/O for the Digital Twin Safety platform:

  Storage (S3-compatible object storage)
  ───────────────────────────────────────
  • Frame evidence JPEG images are uploaded at
      <bucket>/<camera_id>/YYYY/MM/DD/HH/<frame_id>.jpg
  • Private bucket  → creates a 24-hour signed URL per frame.
  • Public bucket   → returns the permanent public URL.

  Database
  ────────
  All events land in one table (safety_logs) differentiated by event_type:
    "violation"   — PPE / safety non-compliance event
    "attendance"  — check_in / presence / check_out
    "hoi_action"  — HICO-DET / V-COCO human-object interaction label

  The safety_logs DDL expected in Supabase:
  ┌─────────────────────────────────────────────────────────────────┐
  │ id              uuid  default gen_random_uuid() primary key     │
  │ frame_id        text                                            │
  │ event_id        text                                            │
  │ event_type      text    -- violation / attendance / hoi_action  │
  │ worker_id       text                                            │
  │ wallet_address  text                                            │
  │ camera_id       text                                            │
  │ timestamp_utc   timestamptz                                     │
  │ violation_type  text                                            │
  │ score_delta     integer                                         │
  │ confidence      float8                                          │
  │ attendance_event text                                           │
  │ action_label    text                                            │
  │ object_label    text                                            │
  │ person_box      jsonb                                           │
  │ related_object_box jsonb                                        │
  │ ppe_status      jsonb                                           │
  │ evidence_url    text                                            │
  │ metadata        jsonb  default '{}'                             │
  │ created_at      timestamptz default now()                       │
  └─────────────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any

from supabase import Client, create_client

from ai_logic import ActionLabel, AttendanceUpdate, FrameAnalysisResult, ViolationEvent

LOGGER = logging.getLogger(__name__)


class SupabaseLogger:
    """Async Supabase Storage + DB logger for one safety-monitoring deployment."""

    def __init__(
        self,
        supabase_url: str,
        supabase_key: str,
        bucket: str = "safety-evidence",
        public_bucket: bool = False,
        upload_timeout: float = 8.0,   # seconds before giving up on a frame upload
    ) -> None:
        self.client: Client = create_client(supabase_url, supabase_key)
        self.bucket        = bucket
        self.public_bucket = public_bucket
        self.upload_timeout = upload_timeout
        # Ensure bucket exists (creates if absent, ignores if present)
        self._ensure_bucket()
    def _ensure_bucket(self) -> None:
        """Create storage bucket if it doesn't exist yet."""
        try:
            buckets = [b.name for b in self.client.storage.list_buckets()]
            if self.bucket not in buckets:
                self.client.storage.create_bucket(
                    self.bucket,
                    options={"public": self.public_bucket, "fileSizeLimit": 52_428_800}  # 50 MB
                )
                LOGGER.info("Created Supabase Storage bucket: %s", self.bucket)
            else:
                LOGGER.info("Supabase Storage bucket ready: %s", self.bucket)
        except Exception as exc:
            LOGGER.warning("Could not verify/create bucket '%s': %s", self.bucket, exc)
    # ── Storage ───────────────────────────────────────────────────────────────

    async def upload_frame(
        self,
        camera_id: str,
        frame_id: str,
        ts: datetime,
        image_bytes: bytes,
    ) -> str | None:
        """
        Upload a JPEG frame to Supabase Storage.
        Path: <camera_id>/YYYY/MM/DD/HH/<frame_id>.jpg

        Returns the public URL (public bucket) or a 24-hour signed URL
        (private bucket).  Returns None if the upload fails.
        """
        path = f"{camera_id}/{ts.strftime('%Y/%m/%d/%H')}/{frame_id}.jpg"

        def _do() -> str:
            self.client.storage.from_(self.bucket).upload(
                path=path,
                file=image_bytes,
                file_options={"content-type": "image/jpeg", "upsert": "true"},
            )
            if self.public_bucket:
                return self.client.storage.from_(self.bucket).get_public_url(path)
            # Private bucket → 24 h signed URL
            resp = self.client.storage.from_(self.bucket).create_signed_url(
                path=path, expires_in=86_400
            )
            signed = (
                resp.get("signedURL")
                or resp.get("signedUrl")
                or (resp.get("data") or {}).get("signedUrl")
                or path
            )
            return signed

        try:
            url = await asyncio.wait_for(
                asyncio.to_thread(_do),
                timeout=self.upload_timeout,
            )
            LOGGER.debug("Uploaded frame %s → %s", frame_id[:8], url[:60])
            return url
        except asyncio.TimeoutError:
            LOGGER.warning("Storage upload timed out (%ss)  frame_id=%s  bucket=%s",
                           self.upload_timeout, frame_id[:8], self.bucket)
            return None
        except Exception as exc:
            LOGGER.exception("Storage upload failed  frame_id=%s: %s", frame_id[:8], exc)
            return None

    # ── Database helpers ──────────────────────────────────────────────────────

    async def _insert(self, row: dict[str, Any]) -> None:
        """Fire-and-forget single row insert into safety_logs."""
        def _do() -> None:
            self.client.table("safety_logs").insert(row).execute()

        try:
            await asyncio.to_thread(_do)
        except Exception as exc:
            LOGGER.exception(
                "DB insert failed  event_id=%s  event_type=%s: %s",
                row.get("event_id"), row.get("event_type"), exc,
            )

    # ── Typed log methods ─────────────────────────────────────────────────────

    async def log_violation(
        self,
        event: ViolationEvent,
        evidence_url: str | None,
        frame_id: str,
    ) -> None:
        await self._insert({
            "frame_id":           frame_id,
            "event_id":           event.event_id,
            "event_type":         "violation",
            "worker_id":          event.worker_id,
            "wallet_address":     event.wallet_address,
            "camera_id":          event.camera_id,
            "timestamp_utc":      event.timestamp_utc.isoformat(),
            "violation_type":     event.violation_type,
            "score_delta":        event.score_delta,
            "confidence":         event.confidence,
            "person_box":         event.person_box.model_dump(mode="json"),
            "related_object_box": (
                event.related_object_box.model_dump(mode="json")
                if event.related_object_box else None
            ),
            "ppe_status":         event.ppe_status.model_dump(mode="json"),
            "evidence_url":       evidence_url,
            "metadata":           event.metadata,
        })

    async def log_attendance(
        self,
        event: AttendanceUpdate,
        frame_id: str,
    ) -> None:
        await self._insert({
            "frame_id":          frame_id,
            "event_id":          f"att_{event.worker_id}_{int(time.time() * 1_000)}",
            "event_type":        "attendance",
            "worker_id":         event.worker_id,
            "wallet_address":    event.wallet_address,
            "camera_id":         event.camera_id,
            "timestamp_utc":     event.timestamp_utc.isoformat(),
            "attendance_event":  event.event,
            "confidence":        event.confidence,
            "metadata":          {},
        })

    async def log_action(
        self,
        action: ActionLabel,
        frame_id: str,
        camera_id: str,
    ) -> None:
        await self._insert({
            "frame_id":           frame_id,
            "event_id":           f"hoi_{action.worker_id}_{int(time.time() * 1_000)}",
            "event_type":         "hoi_action",
            "worker_id":          action.worker_id,
            "camera_id":          camera_id,
            "timestamp_utc":      datetime.now(UTC).isoformat(),
            "action_label":       action.action,
            "object_label":       action.object_label,
            "confidence":         action.confidence,
            "person_box":         action.person_box.model_dump(mode="json"),
            "related_object_box": (
                action.object_box.model_dump(mode="json")
                if action.object_box else None
            ),
            "metadata":           {},
        })

    # ── Bulk frame logger ─────────────────────────────────────────────────────

    async def log_frame_result(
        self,
        result: FrameAnalysisResult,
        image_bytes: bytes,
    ) -> str | None:
        """
        Upload frame image to Supabase Storage then concurrently persist all
        violations, attendance updates, and HOI action labels to safety_logs.

        Returns the evidence URL (or None if upload failed).
        """
        evidence_url = await self.upload_frame(
            camera_id   = result.camera_id,
            frame_id    = result.frame_id,
            ts          = result.timestamp_utc,
            image_bytes = image_bytes,
        )

        # Build all coroutines and run concurrently
        coros: list[asyncio.Coroutine] = []

        for v in result.violations:
            coros.append(self.log_violation(v, evidence_url, result.frame_id))

        for a in result.attendance_updates:
            coros.append(self.log_attendance(a, result.frame_id))

        for act in result.actions:
            coros.append(self.log_action(act, result.frame_id, result.camera_id))

        if coros:
            await asyncio.gather(*coros, return_exceptions=True)

        total = len(result.violations) + len(result.attendance_updates) + len(result.actions)
        LOGGER.info(
            "Logged frame %s  cam=%s  events=%d  evidence=%s",
            result.frame_id[:8], result.camera_id, total,
            "uploaded" if evidence_url else "FAILED",
        )
        return evidence_url
