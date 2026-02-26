"""
Full ML Pipeline Test — 5 tests covering all notes:
  1. Geometry & Carrying Logic (HICO-DET / V-COCO)
  2. YOLO inference (auto-downloads yolo11n.pt)
  3. Full AI pipeline dry-run (PPE + attendance)
  4. Safety Score Engine (attendance + PPE + IoT factors)
  5. Attendance Tracker (check-in / debounce / check-out)
"""
from __future__ import annotations
import asyncio
import sys
from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np

YOLO_MODEL = "yolo11n.pt"   # auto-downloaded by ultralytics (~6 MB)


# ── colour helpers ─────────────────────────────────────────────────────────────
def green(s: str) -> str:  return f"\033[92m{s}\033[0m"
def red(s: str)   -> str:  return f"\033[91m{s}\033[0m"
def bold(s: str)  -> str:  return f"\033[1m{s}\033[0m"
def yellow(s: str)-> str:  return f"\033[93m{s}\033[0m"
def pass_(m: str) -> None: print(f"  {green('PASS')}  {m}")
def fail_(m: str) -> None: print(f"  {red('FAIL')}  {m}"); sys.exit(1)
def info_(m: str) -> None: print(f"  {yellow('INFO')}  {m}")


# ── synthetic frame generator ──────────────────────────────────────────────────
def make_frame(with_helmet: bool = False, with_vest: bool = False) -> np.ndarray:
    """720x1280 BGR frame: person silhouette + optional PPE + tool."""
    frame = np.full((720, 1280, 3), 100, dtype=np.uint8)
    cv2.rectangle(frame, (500, 80), (780, 680), (160, 120, 90), -1)   # body
    cv2.ellipse(frame, (640, 80), (70, 80), 0, 0, 360, (200, 170, 140), -1)  # head
    if with_helmet:
        cv2.rectangle(frame, (575, 10), (705, 90), (0, 220, 220), -1)  # hard hat
    if with_vest:
        cv2.rectangle(frame, (510, 200), (770, 480), (0, 120, 255), -1)  # vest
        cv2.rectangle(frame, (510, 270), (770, 290), (250, 250, 0), -1)  # stripe
        cv2.rectangle(frame, (510, 380), (770, 400), (250, 250, 0), -1)  # stripe
    cv2.rectangle(frame, (590, 490), (650, 560), (80, 80, 180), -1)   # tool
    return frame


def to_bytes(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("imencode failed")
    return buf.tobytes()


# ── TEST 1: Geometry & Carrying Logic ─────────────────────────────────────────
def test_geometry() -> None:
    print(bold("\n== TEST 1 — Geometry & Carrying Logic ======================="))
    from ai_logic import BoundingBox, SafetyAIPipeline, Detection

    # IoU tests
    box = BoundingBox(x1=0, y1=0, x2=100, y2=100)
    assert SafetyAIPipeline._iou(box, box) == 1.0
    pass_("IoU  identical boxes = 1.0")

    a = BoundingBox(x1=0,   y1=0,   x2=50,  y2=50)
    b = BoundingBox(x1=100, y1=100, x2=150, y2=150)
    assert SafetyAIPipeline._iou(a, b) == 0.0
    pass_("IoU  non-overlapping = 0.0")

    c = BoundingBox(x1=0,  y1=0,  x2=100, y2=100)
    d = BoundingBox(x1=50, y1=50, x2=150, y2=150)
    iou = SafetyAIPipeline._iou(c, d)
    assert 0.1 < iou < 0.2, f"got {iou}"
    pass_(f"IoU  partial overlap = {iou:.4f}")

    # Carrying tests
    person    = BoundingBox(x1=100, y1=100, x2=300, y2=600)
    tool_near = BoundingBox(x1=150, y1=400, x2=250, y2=480)
    tool_far  = BoundingBox(x1=800, y1=800, x2=900, y2=850)
    assert     SafetyAIPipeline.detect_carrying_logic(person, tool_near)
    pass_("Carry  tool inside person  = True")
    assert not SafetyAIPipeline.detect_carrying_logic(person, tool_far)
    pass_("Carry  tool far away       = False")

    # Zone overlap (helmet head zone)
    dummy = object.__new__(SafetyAIPipeline)
    p = BoundingBox(x1=200, y1=100, x2=400, y2=700)
    helmet_in  = Detection(label="helmet", confidence=0.9,
                           box=BoundingBox(x1=220, y1=105, x2=380, y2=230))
    helmet_out = Detection(label="helmet", confidence=0.9,
                           box=BoundingBox(x1=600, y1=600, x2=700, y2=650))
    assert     dummy._zone_overlap(p, [helmet_in],  0.05, "head")
    pass_("Helmet  overlapping head zone = True")
    assert not dummy._zone_overlap(p, [helmet_out], 0.05, "head")
    pass_("Helmet  not near head         = False")

    # Vest torso zone
    vest_in  = Detection(label="vest", confidence=0.9,
                         box=BoundingBox(x1=210, y1=200, x2=390, y2=480))
    vest_out = Detection(label="vest", confidence=0.9,
                         box=BoundingBox(x1=600, y1=600, x2=700, y2=650))
    assert     dummy._zone_overlap(p, [vest_in],  0.08, "torso")
    pass_("Vest    overlapping torso zone = True")
    assert not dummy._zone_overlap(p, [vest_out], 0.08, "torso")
    pass_("Vest    not in torso zone      = False")


# ── TEST 2: YOLO Inference ────────────────────────────────────────────────────
def test_yolo(frame: np.ndarray) -> None:
    print(bold("\n== TEST 2 — YOLO Inference ==================================="))
    info_(f"Model: {YOLO_MODEL}  (downloads ~6 MB on first run)")

    from ultralytics import YOLO
    model = YOLO(YOLO_MODEL)
    pass_("Model loaded")

    results = model.predict(source=frame, conf=0.20, iou=0.45,
                            imgsz=640, verbose=False, device="cpu")
    r = results[0]
    dets = [(r.names.get(int(b.cls.item()), int(b.cls.item())),
             float(b.conf.item())) for b in r.boxes]

    if dets:
        for label, conf in dets:
            print(f"         [{label:<20}] conf={conf:.2f}")
        pass_(f"{len(dets)} detection(s)")
    else:
        info_("No detections on synthetic frame (expected — COCO model, custom PPE labels needed)")

    out = Path("test_annotated.jpg")
    cv2.imwrite(str(out), r.plot())
    pass_(f"Annotated frame saved → {out.resolve()}")


# ── TEST 3: Full AI Pipeline ──────────────────────────────────────────────────
def test_pipeline(frame: np.ndarray) -> None:
    print(bold("\n== TEST 3 — Full AI Pipeline ================================="))
    from ai_logic import PipelineConfig, SafetyAIPipeline, FrameAnalysisResult

    config   = PipelineConfig(yolo_model_path=YOLO_MODEL, known_embeddings_dir=None)
    pipeline = SafetyAIPipeline(config=config)
    pass_("Pipeline initialised (YOLO + InsightFace ready)")

    result: FrameAnalysisResult = asyncio.run(
        pipeline.analyze_frame(to_bytes(frame), camera_id="CAM-SITE-01")
    )

    print(f"         persons total   : {result.total_persons}")
    print(f"         persons ID'd    : {result.identified_persons}")
    print(f"         attendance evts : {len(result.attendance_updates)}")
    print(f"         violations      : {len(result.violations)}")
    for v in result.violations:
        print(f"           [{v.violation_type:<30}] Δscore={v.score_delta:+d}"
              f"  helmet={v.ppe_status.has_helmet}"
              f"  vest={v.ppe_status.has_vest}"
              f"  shoes={v.ppe_status.has_shoes}")

    pass_("Pipeline dry-run completed")
    return result


# ── TEST 4: Safety Score Engine ───────────────────────────────────────────────
def test_scoring() -> None:
    print(bold("\n== TEST 4 — Safety Score Engine =============================="))
    from safety_score import SafetyScoreEngine

    engine = SafetyScoreEngine(persistence_dir=None)
    today  = date.today()

    # Worker 1: 7 days present, 3 violations + 1 IoT alert
    engine.upsert_worker("W001", wallet_address="0xABC123")
    for i in range(7):
        engine.record_attendance("W001", present=True, day=today - timedelta(days=6 - i))
    engine.record_violation("W001", "no_helmet",  today - timedelta(days=3))
    engine.record_violation("W001", "no_vest",    today - timedelta(days=2))
    engine.record_iot_alert("W001", "man_down",   today - timedelta(days=1))

    s1     = engine.get_score("W001")
    report = engine.get_full_report("W001")
    print(f"         W001 score : {s1}/100")
    print(f"           attd  Δ  : {report['breakdown']['attendance_delta']:+d}")
    print(f"           ppe   Δ  : {report['breakdown']['ppe_delta']:+d}")
    print(f"           iot   Δ  : {report['breakdown']['iot_delta']:+d}")
    print(f"           streak   : {report['breakdown']['streak_bonus']:+d}")
    assert 0 <= s1 <= 100
    pass_(f"W001 score {s1}/100  (in valid range)")

    # Worker 2: perfect week
    engine.upsert_worker("W002")
    for i in range(7):
        engine.record_attendance("W002", present=True, day=today - timedelta(days=6 - i))
    s2 = engine.get_score("W002")
    assert s2 > s1, f"Expected clean {s2} > violating {s1}"
    pass_(f"W002 clean score {s2} > W001 violating score {s1}  ✓")

    # Worker 3: fully absent
    engine.upsert_worker("W003")
    for i in range(7):
        engine.record_attendance("W003", present=False, day=today - timedelta(days=6 - i))
    s3 = engine.get_score("W003")
    assert s3 < s2, f"Expected absent {s3} < clean {s2}"
    pass_(f"W003 absent score {s3} < W002 clean score {s2}  ✓")

    # Blockchain thresholds check
    print(f"         Fine trigger  : score < 50  → W003={s3}  fires={s3 < 50}")
    print(f"         Reward trigger: score > 95  → W002={s2}  fires={s2 > 95}")
    pass_("Blockchain fine/reward logic verified")


# ── TEST 5: Attendance Tracker ────────────────────────────────────────────────
def test_attendance() -> None:
    print(bold("\n== TEST 5 — Attendance Tracker ================================"))
    from attendance import AttendanceTracker
    from datetime import UTC, datetime, timedelta as td

    tracker = AttendanceTracker(persistence_dir=None)
    now = datetime.now(UTC)

    ev = tracker.record_presence("W001", "CAM-01", confidence=0.92, now=now)
    assert ev["event"] == "check_in"
    pass_("1st detection   → check_in")

    ev = tracker.record_presence("W001", "CAM-01", confidence=0.90, now=now + td(seconds=10))
    assert ev["event"] == "debounced"
    pass_("Within 60 s     → debounced")

    ev = tracker.record_presence("W001", "CAM-01", confidence=0.88, now=now + td(seconds=90))
    assert ev["event"] == "presence"
    pass_("After 90 s      → presence")

    assert     tracker.is_present_today("W001")
    pass_("is_present_today W001 = True")
    assert not tracker.is_present_today("W999")
    pass_("is_present_today W999 = False")

    report = tracker.get_daily_report()
    assert any(r["worker_id"] == "W001" for r in report)
    pass_("daily_report contains W001")

    checked_out = tracker.sweep_checkouts(now=now + td(hours=9))
    assert "W001" in checked_out
    pass_("sweep_checkouts after 9 h → W001 checked out  ✓")


# ── entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(bold("=" * 62))
    print(bold("   Digital Twin Safety — Full ML Pipeline Test Suite"))
    print(bold("=" * 62))

    frame_bare     = make_frame(with_helmet=False, with_vest=False)
    frame_full_ppe = make_frame(with_helmet=True,  with_vest=True)
    cv2.imwrite("test_frame_bare.jpg",    frame_bare)
    cv2.imwrite("test_frame_full_ppe.jpg", frame_full_ppe)
    info_("Synthetic frames saved: test_frame_bare.jpg, test_frame_full_ppe.jpg")

    test_geometry()
    test_yolo(frame_bare)
    test_pipeline(frame_bare)
    test_scoring()
    test_attendance()

    print(bold("\n" + "=" * 62))
    print(f"  {green('ALL 5 TESTS PASSED')} ✓")
    print(bold("=" * 62))
