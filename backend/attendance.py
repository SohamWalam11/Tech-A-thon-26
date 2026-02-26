"""
Facial Attendance Tracker
=========================
Converts InsightFace-detected presences from the CV pipeline into
structured attendance check-in / check-out / presence events.

- First detection of the day = check_in
- Repeated detection within same day = presence (debounced)
- No detection after CHECKOUT_TIMEOUT = check_out (passive)

Design: in-memory with optional JSON persistence per worker per day.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

LOGGER = logging.getLogger(__name__)

# Minimum seconds between logging a "presence" ping (debounce)
PRESENCE_DEBOUNCE_SECONDS = 60

# Hours without a detection before emitting a check_out
CHECKOUT_TIMEOUT_HOURS = 8


@dataclass
class AttendanceSession:
    worker_id: str
    date: date
    checked_in_at: datetime | None = None
    checked_out_at: datetime | None = None
    last_seen: datetime | None = None
    presence_pings: int = 0


class AttendanceTracker:

    def __init__(self, persistence_dir: str | None = None) -> None:
        # {worker_id: AttendanceSession}
        self._sessions: dict[str, AttendanceSession] = {}
        self._persistence_dir = Path(persistence_dir) if persistence_dir else None
        if self._persistence_dir:
            self._persistence_dir.mkdir(parents=True, exist_ok=True)

    def record_presence(
        self,
        worker_id: str,
        camera_id: str,
        confidence: float,
        now: datetime | None = None,
    ) -> dict[str, str | float]:
        """
        Call this every time the CV pipeline identifies a worker in a frame.
        Returns a dict with the event type and metadata.
        """
        now = now or datetime.now(UTC)
        today = now.date()
        session = self._sessions.get(worker_id)

        # New day or first ever seen
        if session is None or session.date != today:
            session = AttendanceSession(worker_id=worker_id, date=today)
            self._sessions[worker_id] = session

        event: str

        if session.checked_in_at is None:
            # First detection today → CHECK IN
            session.checked_in_at = now
            session.last_seen = now
            session.presence_pings = 1
            event = "check_in"
            LOGGER.info("[ATTENDANCE] check_in  worker=%s  cam=%s", worker_id, camera_id)

        else:
            # Debounce repeated pings
            seconds_since = (now - session.last_seen).total_seconds()
            if seconds_since < PRESENCE_DEBOUNCE_SECONDS:
                return {
                    "event": "debounced",
                    "worker_id": worker_id,
                    "camera_id": camera_id,
                }
            session.last_seen = now
            session.presence_pings += 1
            event = "presence"

        self._persist(session)
        return {
            "event": event,
            "worker_id": worker_id,
            "camera_id": camera_id,
            "confidence": confidence,
            "timestamp_utc": now.isoformat(),
        }

    def sweep_checkouts(self, now: datetime | None = None) -> list[str]:
        """
        Call periodically (e.g., every hour) to emit passive check-outs
        for workers not seen for CHECKOUT_TIMEOUT_HOURS.
        Returns list of worker_ids that were checked out.
        """
        now = now or datetime.now(UTC)
        checked_out: list[str] = []
        for worker_id, session in self._sessions.items():
            if session.checked_in_at is None:
                continue
            if session.checked_out_at is not None:
                continue
            if session.last_seen is None:
                continue
            hours_absent = (now - session.last_seen).total_seconds() / 3600
            if hours_absent >= CHECKOUT_TIMEOUT_HOURS:
                session.checked_out_at = now
                checked_out.append(worker_id)
                LOGGER.info("[ATTENDANCE] check_out worker=%s (timeout)", worker_id)
                self._persist(session)
        return checked_out

    def get_daily_report(self, day: date | None = None) -> list[dict]:
        day = day or date.today()
        report = []
        for session in self._sessions.values():
            if session.date != day:
                continue
            report.append({
                "worker_id": session.worker_id,
                "date": session.date.isoformat(),
                "checked_in_at":  session.checked_in_at.isoformat() if session.checked_in_at else None,
                "checked_out_at": session.checked_out_at.isoformat() if session.checked_out_at else None,
                "last_seen":      session.last_seen.isoformat() if session.last_seen else None,
                "presence_pings": session.presence_pings,
                "status": "present" if session.checked_in_at else "absent",
            })
        return report

    def is_present_today(self, worker_id: str) -> bool:
        session = self._sessions.get(worker_id)
        if not session:
            return False
        return session.date == date.today() and session.checked_in_at is not None

    # ── persistence ────────────────────────────────────────────────────────────

    def _persist(self, session: AttendanceSession) -> None:
        if not self._persistence_dir:
            return
        try:
            path = self._persistence_dir / f"{session.worker_id}_{session.date}.json"
            payload = {
                "worker_id": session.worker_id,
                "date": session.date.isoformat(),
                "checked_in_at":  session.checked_in_at.isoformat() if session.checked_in_at else None,
                "checked_out_at": session.checked_out_at.isoformat() if session.checked_out_at else None,
                "last_seen":      session.last_seen.isoformat() if session.last_seen else None,
                "presence_pings": session.presence_pings,
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            LOGGER.exception("Failed to persist attendance for %s: %s", session.worker_id, exc)
