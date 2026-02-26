"""
Safety Score Engine
===================
Computes a dynamic worker Safety Score (0-100) from three predictive
factors described in project notes:

  1. Attendance       — present/absent history (rolling days)
  2. Health Parameter — IoT sensor data (Man-Down events, vitals)
  3. Compliant / Non-Compliant — PPE violations from CV pipeline

Score starts at 100 and is reduced by violations and absence.
Compliance streaks and full-attendance days award bonus points.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


# ────────────────────────── constants ──────────────────────────────────────────

VIOLATION_WEIGHTS: dict[str, int] = {
    "no_helmet":                    -15,
    "no_vest":                      -10,
    "no_safety_shoes":               -8,
    "unsafe_tool_handling":          -6,
    "unauthorized_tool_possession":  -8,
    "man_down":                     -20,   # from IoT
    "freefall_impact":              -20,   # from IoT
    "boundary_breach":              -12,
}

ATTENDANCE_ABSENT_PENALTY    = -5   # per missed day
ATTENDANCE_PRESENT_BONUS     =  2   # per full compliant day
COMPLIANCE_STREAK_BONUS      =  5   # every 5 consecutive clean days
IOT_HEALTH_ALERT_PENALTY     = -10  # abnormal vitals from ESP32

MIN_SCORE  =   0
MAX_SCORE  = 100
BASE_SCORE = 100


# ────────────────────────── data models ────────────────────────────────────────

@dataclass
class DailyRecord:
    date: date
    present: bool = False
    ppe_violations: list[str] = field(default_factory=list)
    iot_alerts: list[str] = field(default_factory=list)


@dataclass
class WorkerScoreState:
    worker_id: str
    wallet_address: str = ""
    records: list[DailyRecord] = field(default_factory=list)
    compliance_streak: int = 0
    last_updated: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def score(self) -> int:
        return SafetyScoreEngine.compute_from_state(self)


# ────────────────────────── engine ─────────────────────────────────────────────

class SafetyScoreEngine:

    def __init__(self, persistence_dir: str | None = None) -> None:
        self._states: dict[str, WorkerScoreState] = {}
        self._persistence_dir = Path(persistence_dir) if persistence_dir else None
        if self._persistence_dir:
            self._persistence_dir.mkdir(parents=True, exist_ok=True)
            self._load_all()

    # ── public API ─────────────────────────────────────────────────────────────

    def record_attendance(self, worker_id: str, present: bool, day: date | None = None) -> None:
        record = self._get_or_create_today(worker_id, day)
        record.present = present
        self._save(worker_id)

    def record_violation(self, worker_id: str, violation_type: str, day: date | None = None) -> None:
        record = self._get_or_create_today(worker_id, day)
        record.ppe_violations.append(violation_type)
        self._save(worker_id)

    def record_iot_alert(self, worker_id: str, alert_type: str, day: date | None = None) -> None:
        record = self._get_or_create_today(worker_id, day)
        record.iot_alerts.append(alert_type)
        self._save(worker_id)

    def get_score(self, worker_id: str) -> int:
        state = self._states.get(worker_id)
        if not state:
            return BASE_SCORE
        return self.compute_from_state(state)

    def get_full_report(self, worker_id: str) -> dict[str, Any]:
        state = self._states.get(worker_id)
        if not state:
            return {"worker_id": worker_id, "score": BASE_SCORE, "details": {}}

        score, breakdown = self._compute_with_breakdown(state)
        return {
            "worker_id": worker_id,
            "wallet_address": state.wallet_address,
            "score": score,
            "compliance_streak_days": state.compliance_streak,
            "last_updated": state.last_updated.isoformat(),
            "breakdown": breakdown,
        }

    def upsert_worker(self, worker_id: str, wallet_address: str = "") -> None:
        if worker_id not in self._states:
            self._states[worker_id] = WorkerScoreState(
                worker_id=worker_id, wallet_address=wallet_address
            )
        else:
            self._states[worker_id].wallet_address = wallet_address
        self._save(worker_id)

    # ── core scoring algorithm ─────────────────────────────────────────────────

    @staticmethod
    def compute_from_state(state: WorkerScoreState) -> int:
        score, _ = SafetyScoreEngine._compute_with_breakdown(state)
        return score

    @staticmethod
    def _compute_with_breakdown(state: WorkerScoreState) -> tuple[int, dict[str, Any]]:
        score = BASE_SCORE
        breakdown: dict[str, Any] = {
            "attendance_delta": 0,
            "ppe_delta": 0,
            "iot_delta": 0,
            "streak_bonus": 0,
            "violations": [],
        }

        # ── rolling 30 days only ──
        cutoff = date.today() - timedelta(days=30)
        records = [r for r in state.records if r.date >= cutoff]

        streak = 0
        for rec in sorted(records, key=lambda r: r.date):

            # 1. Attendance factor
            if not rec.present:
                score += ATTENDANCE_ABSENT_PENALTY
                breakdown["attendance_delta"] += ATTENDANCE_ABSENT_PENALTY
                streak = 0
                continue

            score += ATTENDANCE_PRESENT_BONUS
            breakdown["attendance_delta"] += ATTENDANCE_PRESENT_BONUS

            # 2. PPE compliance factor
            for vtype in rec.ppe_violations:
                delta = VIOLATION_WEIGHTS.get(vtype, -5)
                score += delta
                breakdown["ppe_delta"] += delta
                breakdown["violations"].append({"type": vtype, "delta": delta, "date": rec.date.isoformat()})

            # 3. IoT health parameter factor
            for alert in rec.iot_alerts:
                delta = VIOLATION_WEIGHTS.get(alert, IOT_HEALTH_ALERT_PENALTY)
                score += delta
                breakdown["iot_delta"] += delta

            # Streak: clean days (present + no PPE violations)
            if not rec.ppe_violations and not rec.iot_alerts:
                streak += 1
                if streak % 5 == 0:
                    score += COMPLIANCE_STREAK_BONUS
                    breakdown["streak_bonus"] += COMPLIANCE_STREAK_BONUS

        return max(MIN_SCORE, min(MAX_SCORE, score)), breakdown

    # ── helpers ────────────────────────────────────────────────────────────────

    def _get_or_create_today(self, worker_id: str, day: date | None) -> DailyRecord:
        target = day or date.today()
        if worker_id not in self._states:
            self._states[worker_id] = WorkerScoreState(worker_id=worker_id)

        state = self._states[worker_id]
        for rec in state.records:
            if rec.date == target:
                return rec

        new_rec = DailyRecord(date=target)
        state.records.append(new_rec)
        return new_rec

    def _save(self, worker_id: str) -> None:
        if not self._persistence_dir:
            return
        state = self._states.get(worker_id)
        if not state:
            return
        try:
            payload = {
                "worker_id": state.worker_id,
                "wallet_address": state.wallet_address,
                "compliance_streak": state.compliance_streak,
                "records": [
                    {
                        "date": r.date.isoformat(),
                        "present": r.present,
                        "ppe_violations": r.ppe_violations,
                        "iot_alerts": r.iot_alerts,
                    }
                    for r in state.records
                ],
            }
            path = self._persistence_dir / f"{worker_id}.json"
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            LOGGER.exception("Failed to persist score state for %s: %s", worker_id, exc)

    def _load_all(self) -> None:
        if not self._persistence_dir:
            return
        for f in self._persistence_dir.glob("*.json"):
            try:
                raw = json.loads(f.read_text(encoding="utf-8"))
                records = [
                    DailyRecord(
                        date=date.fromisoformat(r["date"]),
                        present=r["present"],
                        ppe_violations=r.get("ppe_violations", []),
                        iot_alerts=r.get("iot_alerts", []),
                    )
                    for r in raw.get("records", [])
                ]
                self._states[raw["worker_id"]] = WorkerScoreState(
                    worker_id=raw["worker_id"],
                    wallet_address=raw.get("wallet_address", ""),
                    records=records,
                    compliance_streak=raw.get("compliance_streak", 0),
                )
            except (KeyError, ValueError, OSError) as exc:
                LOGGER.exception("Failed to load score state %s: %s", f, exc)
        LOGGER.info("Loaded score states for %d workers", len(self._states))
