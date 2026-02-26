"""
live_camera.py — Digital Twin Safety: Live Camera Monitor
==========================================================

Captures video frames from a webcam or RTSP/HTTP stream, runs the full
ML inference pipeline, annotates and displays each processed frame, then
logs every event (violation, attendance, HOI action) plus the JPEG evidence
image to Supabase.

Pipeline per processed frame
─────────────────────────────
  VideoCapture (OpenCV)
       │  raw BGR frame
       ▼
  SafetyAIPipeline.analyze_frame()
       ├─ YOLOv11 PPE + tools detection   (RoboFlow Universe labels)
       ├─ InsightFace ArcFace recognition  (worker identity)
       ├─ Zone-overlap PPE compliance      (helmet / vest / shoes)
       └─ HICO-DET / V-COCO HOI labels    (carrying/operating tools)
       │  FrameAnalysisResult
       ▼
  AttendanceTracker  ──►  SafetyScoreEngine
       │
       ▼
  annotate_frame()       ─── draws boxes, PPE status, action labels
       │  BGR frame with overlays
       ▼
  cv2.imshow()           (disabled with --no-display)
       │
       ▼
  SupabaseLogger.log_frame_result()
       ├─ upload JPEG → Supabase Storage (S3-compatible)
       └─ INSERT violations / attendance / actions → safety_logs table

Usage
─────
  python live_camera.py                         # webcam 0, CAM_01, 5 fps
  python live_camera.py --camera 1              # second webcam
  python live_camera.py --camera rtsp://...     # RTSP stream
  python live_camera.py --fps 10 --no-display   # headless at 10 fps
  python live_camera.py --max-frames 60         # process 60 frames then exit

Environment (.env required)
───────────────────────────
  YOLO_MODEL_PATH          path to trained YOLO weights (.pt)
  SUPABASE_URL             https://<project>.supabase.co
  SUPABASE_SERVICE_KEY     service-role key (not anon)
  INSIGHTFACE_MODEL        optional, default buffalo_l
  KNOWN_EMBEDDINGS_DIR     optional, path with worker .npy + .json files
  SUPABASE_BUCKET          optional, default safety-evidence
  SUPABASE_PUBLIC_BUCKET   optional, true / false (default false)
  ATTENDANCE_DIR           optional, path for attendance JSON persistence
  SCORE_DIR                optional, path for score JSON persistence
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

import cv2

LOGGER = logging.getLogger(__name__)


# ─────────────────────────── env / config loading ─────────────────────────────

def _load_env() -> dict:
    """
    Load .env and return config dict.
    Only YOLO_MODEL_PATH is truly required — Supabase degrades to offline
    and the model path auto-detects common filenames if not set.
    """
    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).parent / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
            LOGGER.info(".env loaded from %s", env_path)
        else:
            LOGGER.warning(".env not found — using system environment variables only")
    except ImportError:
        pass  # python-dotenv not installed; rely on real env vars

    # ── auto-detect YOLO model ────────────────────────────────────────────────
    model_path = os.environ.get("YOLO_MODEL_PATH", "")
    if not model_path or not Path(model_path).exists():
        # search common locations
        candidates = [
            Path("yolo11n.pt"),
            Path("yolo11s.pt"),
            Path("models/yolo11-safety.pt"),
            Path("models/yolo11n.pt"),
            Path("yolov8n.pt"),
        ]
        for c in candidates:
            full = Path(__file__).parent / c
            if full.exists():
                model_path = str(full)
                LOGGER.info("Auto-detected YOLO model: %s", model_path)
                break
        if not model_path:
            LOGGER.error(
                "No YOLO model found. Set YOLO_MODEL_PATH in .env or place "
                "yolo11n.pt in %s", Path(__file__).parent
            )
            sys.exit(1)

    # ── Supabase — optional (offline fallback if not configured) ─────────────
    sb_url = os.environ.get("SUPABASE_URL", "")
    sb_key = os.environ.get("SUPABASE_SERVICE_KEY", "")
    supabase_ready = bool(sb_url and sb_key and "YOUR" not in sb_key)
    if not supabase_ready:
        LOGGER.warning(
            "SUPABASE_URL / SUPABASE_SERVICE_KEY not set — running offline "
            "(violations and attendance will be logged to console only)"
        )

    known_dir = os.environ.get("KNOWN_EMBEDDINGS_DIR", "").strip() or None
    if known_dir and not Path(known_dir).exists():
        LOGGER.warning(
            "KNOWN_EMBEDDINGS_DIR=%s does not exist — face recognition disabled", known_dir
        )
        known_dir = None

    return {
        "yolo_model_path":        model_path,
        "insightface_model_name": os.environ.get("INSIGHTFACE_MODEL",
                                  os.environ.get("INSIGHTFACE_MODEL_NAME", "buffalo_l")),
        "known_embeddings_dir":   known_dir,
        "supabase_url":           sb_url,
        "supabase_key":           sb_key,
        "supabase_ready":         supabase_ready,
        "supabase_bucket":        os.environ.get("SUPABASE_BUCKET", "safety-evidence"),
        "public_bucket":          os.environ.get("SUPABASE_PUBLIC_BUCKET", "false").lower() == "true",
        "attendance_dir":         os.environ.get("ATTENDANCE_DIR", "attendance_data"),
        "score_dir":              os.environ.get("SCORE_DIR", "score_data"),
    }


# ─────────────────────────── main async loop ──────────────────────────────────

async def run(
    camera_source: str | int,
    camera_id: str,
    target_fps: float,
    display: bool,
    max_frames: int | None,
) -> None:
    """Open camera, run inference loop, log everything to Supabase."""

    cfg = _load_env()

    # ── initialise components ──────────────────────────────────────────────
    LOGGER.info("Loading AI models …")
    from ai_logic import PipelineConfig, SafetyAIPipeline
    pipeline = SafetyAIPipeline(
        config=PipelineConfig(
            yolo_model_path         = cfg["yolo_model_path"],
            insightface_model_name  = cfg["insightface_model_name"],
            known_embeddings_dir    = cfg["known_embeddings_dir"],
        )
    )

    from supabase_logger import SupabaseLogger
    logger: SupabaseLogger | None = None
    if cfg["supabase_ready"]:
        try:
            logger = SupabaseLogger(
                supabase_url   = cfg["supabase_url"],
                supabase_key   = cfg["supabase_key"],
                bucket         = cfg["supabase_bucket"],
                public_bucket  = cfg["public_bucket"],
            )
            LOGGER.info("Supabase logger connected — bucket=%s", cfg["supabase_bucket"])
        except Exception as exc:
            LOGGER.warning("Supabase init failed (%s) — running offline", exc)
            logger = None
    else:
        LOGGER.info("Supabase offline mode — events logged to console only")

    from attendance import AttendanceTracker
    tracker = AttendanceTracker(persistence_dir=cfg["attendance_dir"])

    from safety_score import SafetyScoreEngine
    scorer = SafetyScoreEngine(persistence_dir=cfg["score_dir"])

    # ── open capture device ────────────────────────────────────────────────
    src = int(camera_source) if str(camera_source).isdigit() else camera_source
    LOGGER.info("Opening camera: %s", src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        LOGGER.error("Cannot open camera: %s", camera_source)
        sys.exit(1)

    # Try to set a reasonable capture resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    frame_interval   = 1.0 / max(0.1, target_fps)  # seconds between inferences
    last_infer_ts    = 0.0
    last_sweep_ts    = time.time()
    frames_processed = 0
    consecutive_fails = 0

    LOGGER.info(
        "Camera ready — processing at %.1f fps.  "
        "Press Q or Esc in the display window to quit.",
        target_fps,
    )

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                consecutive_fails += 1
                if consecutive_fails > 30:
                    LOGGER.error("Camera read failed 30 times in a row. Exiting.")
                    break
                await asyncio.sleep(0.05)
                continue
            consecutive_fails = 0

            # ── passive checkout sweep every 5 minutes ─────────────────────
            if time.time() - last_sweep_ts >= 300:
                checked_out = tracker.sweep_checkouts()
                for wid in checked_out:
                    LOGGER.info("[ATTENDANCE] passive checkout: %s", wid)
                    scorer.record_attendance(wid, present=False)
                last_sweep_ts = time.time()

            # ── raw video preview at full camera fps ───────────────────────
            if display:
                cv2.imshow(f"Safety Monitor [{camera_id}]", frame)

            # ── throttle inference to target_fps ──────────────────────────
            now = time.monotonic()
            if now - last_infer_ts < frame_interval:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # Q or Esc
                    LOGGER.info("Quit requested via keypress.")
                    break
                continue
            last_infer_ts = now

            # ── encode frame to JPEG bytes ─────────────────────────────────
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                LOGGER.warning("JPEG encode failed — skipping frame.")
                continue
            image_bytes = buf.tobytes()

            # ── run full inference pipeline ────────────────────────────────
            try:
                result = await pipeline.analyze_frame(
                    image_bytes=image_bytes,
                    camera_id=camera_id,
                )
            except Exception as exc:
                LOGGER.exception("Inference error: %s", exc)
                continue

            frames_processed += 1

            # ── attendance tracking (debounce + check_in logic) ────────────
            for att in result.attendance_updates:
                att_result = tracker.record_presence(
                    worker_id  = att.worker_id,
                    camera_id  = camera_id,
                    confidence = att.confidence,
                )
                event_name = att_result.get("event", "")
                if event_name in ("check_in", "presence"):
                    scorer.record_attendance(att.worker_id, present=True)
                    LOGGER.info(
                        "[ATTENDANCE] %-10s  worker=%-12s  cam=%s  conf=%.2f",
                        event_name, att.worker_id, camera_id, att.confidence,
                    )
                # Propagate refined event type back to the AttendanceUpdate
                # so the Supabase logger receives the correct value
                att.event = event_name if event_name != "debounced" else "presence"

            # ── safety score engine ────────────────────────────────────────
            for v in result.violations:
                if v.worker_id:
                    scorer.record_violation(v.worker_id, v.violation_type)

            # ── annotate frame with boxes + labels ─────────────────────────
            annotated = pipeline.annotate_frame(frame.copy(), result)

            if display:
                cv2.imshow(f"Safety Monitor [{camera_id}] — ANALYSED", annotated)

            # ── console summary ────────────────────────────────────────────
            if result.violations:
                vlist = ", ".join(v.violation_type for v in result.violations)
                LOGGER.warning(
                    "VIOLATIONS  cam=%-8s  frame=%s  [%s]",
                    camera_id, result.frame_id[:8], vlist,
                )
            if result.actions:
                alist = ", ".join(a.action for a in result.actions)
                LOGGER.info("HOI ACTIONS cam=%-8s  [%s]", camera_id, alist)
            if result.attendance_updates and any(
                u.event == "check_in" for u in result.attendance_updates
            ):
                wids = [u.worker_id for u in result.attendance_updates if u.event == "check_in"]
                LOGGER.info("CHECK-IN    cam=%-8s  workers=%s", camera_id, wids)

            # ── log to Supabase (non-blocking — schedule in background) ────
            # Only log frames that have something worth recording
            if logger and (result.violations or result.attendance_updates or result.actions):
                asyncio.ensure_future(
                    logger.log_frame_result(result, image_bytes)
                )

            # ── stop conditions ────────────────────────────────────────────
            if max_frames and frames_processed >= max_frames:
                LOGGER.info("Reached max-frames=%d. Stopping.", max_frames)
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                LOGGER.info("Quit requested via keypress.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        LOGGER.info(
            "Shutdown complete.  Camera released.  Processed %d frames.",
            frames_processed,
        )


# ─────────────────────────── CLI entry-point ──────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Digital Twin Safety — Live Camera Monitor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--camera", default="0",
        help="Camera index (0, 1 …) or RTSP / HTTP URL",
    )
    p.add_argument(
        "--camera-id", default="CAM_01",
        help="Logical camera identifier used in Supabase logs and storage paths",
    )
    p.add_argument(
        "--fps", default=5.0, type=float,
        help="Frames to run inference on per second (independent of camera fps)",
    )
    p.add_argument(
        "--no-display", action="store_true",
        help="Run headless — no OpenCV windows (use on servers / containers)",
    )
    p.add_argument(
        "--max-frames", default=None, type=int,
        help="Exit after processing this many frames (useful for testing)",
    )
    return p


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    args = _build_parser().parse_args()
    asyncio.run(
        run(
            camera_source = args.camera,
            camera_id     = args.camera_id,
            target_fps    = args.fps,
            display       = not args.no_display,
            max_frames    = args.max_frames,
        )
    )


if __name__ == "__main__":
    main()
