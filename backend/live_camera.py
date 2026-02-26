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
  python live_camera.py                         # webcam 0, CAM_01, auto fps
  python live_camera.py --camera 1              # second webcam
  python live_camera.py --camera rtsp://...     # RTSP stream
  python live_camera.py --camera video.mp4      # video file
  python live_camera.py --fps 30 --no-display   # headless at 30 fps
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
    if model_path:
        model_candidate = Path(model_path)
        model_abs = model_candidate if model_candidate.is_absolute() else (Path(__file__).parent / model_candidate)
        if model_abs.exists():
            model_path = str(model_abs)
    if not model_path or not Path(model_path).exists():
        # search common locations
        candidates = [
            Path("models/yolov8m-ppe-safety.pt"),   # downloaded by download_ppe_model.py
            Path("models/yolov8s-ppe-safety.pt"),
            Path("models/yolov8n-ppe-safety.pt"),
            Path("models/yolo11-safety.pt"),
            Path("yolo11n.pt"),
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
                "a .pt model in %s", Path(__file__).parent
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
        "conf_threshold":          float(os.environ.get("YOLO_CONF_THRESHOLD", "0.20")),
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
            conf_threshold          = cfg["conf_threshold"],
        )
    )

    logger = None
    if cfg["supabase_ready"]:
        try:
            from supabase_logger import SupabaseLogger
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
    is_video_file = isinstance(src, str) and not src.startswith(("rtsp://", "http://", "https://"))

    LOGGER.info("Opening camera: %s", src)

    # For webcam indices, try DirectShow backend first (better on Windows)
    if isinstance(src, int):
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        LOGGER.error("Cannot open camera: %s", camera_source)
        sys.exit(1)

    # Camera settings (skip for video files — they have their own resolution)
    if not is_video_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    # ── camera warmup — discard initial auto-exposure frames ───────────
    if not is_video_file:
        LOGGER.info("Warming up camera (discarding initial frames)...")
        for _ in range(20):
            cap.read()
        import time as _t; _t.sleep(0.3)
    else:
        LOGGER.info("Video file source — skipping warmup")

    # ── camera health check — verify we get usable frames ──────────────
    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        LOGGER.error("Camera/video read failed during health check!")
        sys.exit(1)
    # For video files, rewind to start after health check
    if is_video_file:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    import numpy as _np
    frame_std = float(_np.std(test_frame))
    frame_mean = float(_np.mean(test_frame))
    h, w = test_frame.shape[:2]
    LOGGER.info("Camera health: %dx%d  mean=%.1f  std=%.1f", w, h, frame_mean, frame_std)

    if frame_std < 15.0:
        LOGGER.warning(
            "========================================\n"
            "  CAMERA ISSUE DETECTED!\n"
            "  Frame is nearly blank (std=%.1f)\n"
            "  Possible causes:\n"
            "    - Privacy shutter is CLOSED\n"
            "    - Lens is covered / blocked\n"
            "    - IR camera selected instead of RGB\n"
            "  The system will still run, but detections\n"
            "  will not work until the camera is fixed.\n"
            "========================================",
            frame_std,
        )
    else:
        LOGGER.info("Camera feed looks good (std=%.1f) ✓", frame_std)

    # target_fps: -1.0 = adaptive (auto), 0 = unlimited, >0 = hard cap
    _ADAPTIVE = (target_fps < 0)
    if _ADAPTIVE:
        frame_interval = 0.0        # start unlimited; self-adjusts after first inference
    elif target_fps == 0:
        frame_interval = 0.0        # unlimited — run as fast as possible
    else:
        frame_interval = 1.0 / target_fps

    last_infer_ts    = 0.0
    last_sweep_ts    = time.time()
    frames_processed = 0
    consecutive_fails = 0
    # ── real FPS tracking ───────────────────────────────────────────
    fps_bucket_ts    = time.monotonic()
    fps_bucket_count = 0
    display_fps      = 0.0

    fps_label = "auto" if _ADAPTIVE else ("unlimited" if target_fps == 0 else f"{target_fps:.1f}")
    LOGGER.info(
        "Camera ready — FPS mode: %s.  Press Q or Esc to quit.", fps_label
    )
    window_name = f"Safety Monitor [{camera_id}]"
    if display:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 1280, 720)
        except cv2.error:
            LOGGER.warning("OpenCV GUI not available — switching to headless mode")
            display = False

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                # For video files: loop back to start
                if is_video_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    LOGGER.info("Video file ended — looping back to start")
                    continue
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

            # ── throttle inference to target_fps ──────────────────────────
            now = time.monotonic()
            if now - last_infer_ts < frame_interval:
                if display:
                    preview = frame.copy()
                    cv2.putText(
                        preview,
                        "LIVE INPUT (preview)",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        (0, 255, 180),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(window_name, preview)
                # Drain buffered frames so we always get the LATEST from camera
                # when we next run inference — avoids processing stale frames
                cap.grab()
                if display:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # Q or Esc
                        LOGGER.info("Quit requested via keypress.")
                        break
                continue
            last_infer_ts = now

            # ── run full inference pipeline (NO JPEG encode/decode roundtrip) ─
            # Pass the BGR numpy array directly — much faster than bytes path.
            infer_start = time.monotonic()
            try:
                result = await pipeline.analyze_frame_direct(
                    frame=frame,
                    camera_id=camera_id,
                )
            except Exception as exc:
                LOGGER.exception("Inference error: %s", exc)
                if display:
                    err_frame = frame.copy()
                    cv2.putText(
                        err_frame,
                        "Inference error - showing live input",
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(window_name, err_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        LOGGER.info("Quit requested via keypress.")
                        break
                continue
            infer_ms = (time.monotonic() - infer_start) * 1000

            frames_processed += 1

            # Log per-frame summary
            det_count = len(result.raw_detections) if hasattr(result, 'raw_detections') else 0
            if det_count > 0 or result.total_persons > 0:
                LOGGER.info(
                    "  frame#%d  detections=%d  persons=%d  violations=%d  infer=%.0fms",
                    frames_processed, det_count, result.total_persons,
                    len(result.violations), infer_ms,
                )

            # Adaptive FPS: set interval = measured inference time + 10 % buffer
            # so the pipeline runs at ~100% utilisation without queuing.
            if _ADAPTIVE:
                frame_interval = (infer_ms / 1000.0) * 1.10

            # Track real inference FPS
            fps_bucket_count += 1
            elapsed = now - fps_bucket_ts
            if elapsed >= 2.0:
                display_fps = fps_bucket_count / elapsed
                fps_bucket_count = 0
                fps_bucket_ts = now
                LOGGER.info(
                    "  infer FPS=%.1f  last_infer=%.0f ms%s",
                    display_fps, infer_ms,
                    "  [adaptive]" if _ADAPTIVE else "",
                )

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
            annotated = pipeline.annotate_frame(frame, result)            # Detection count overlay (bottom-left)
            det_count = len(result.raw_detections) if hasattr(result, 'raw_detections') else 0
            det_txt = f"Detections: {det_count} | Persons: {result.total_persons} | Violations: {len(result.violations)}"
            cv2.putText(
                annotated, det_txt,
                (8, annotated.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
            )            # Overlay real FPS in top-right corner
            if display_fps > 0:
                fps_txt = f"inf {display_fps:.1f} fps"
                (tw, th), _ = cv2.getTextSize(
                    fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
                )
                cv2.putText(
                    annotated, fps_txt,
                    (annotated.shape[1] - tw - 8, th + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 200), 1, cv2.LINE_AA,
                )

            if display:
                cv2.imshow(window_name, annotated)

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
            # Encode to JPEG lazily — only when there is something to upload.
            if logger and (result.violations or result.attendance_updates or result.actions):
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                evidence_bytes = buf.tobytes() if ok else b""
                asyncio.ensure_future(
                    logger.log_frame_result(result, evidence_bytes)
                )

            # ── stop conditions ────────────────────────────────────────────
            if max_frames and frames_processed >= max_frames:
                LOGGER.info("Reached max-frames=%d. Stopping.", max_frames)
                break

            if display:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    LOGGER.info("Quit requested via keypress.")
                    break

    finally:
        cap.release()
        if display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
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
        help=(
            "Camera index (0, 1 …), RTSP/HTTP URL, or path to a video file "
            "(e.g. construction.mp4). Use a video file to test without a physical camera."
        ),
    )
    p.add_argument(
        "--camera-id", default="CAM_01",
        help="Logical camera identifier used in Supabase logs and storage paths",
    )
    p.add_argument(
        "--fps", default="auto",
        help=(
            "Max inference FPS. 'auto' (default) = adapt to hardware: "
            "measures actual inference time and keeps up without queue buildup. "
            "Use a number (e.g. 15) to hard-cap. Use 0 for unlimited."
        ),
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
    # Parse --fps: "auto" -> -1.0, "0" -> 0.0 (unlimited), else float cap
    raw_fps = args.fps
    if str(raw_fps).lower() == "auto":
        fps_val: float = -1.0   # sentinel for adaptive mode
    else:
        try:
            fps_val = float(raw_fps)
        except ValueError:
            print(f"ERROR: --fps must be a number or 'auto', got: {raw_fps}")
            sys.exit(1)

    asyncio.run(
        run(
            camera_source = args.camera,
            camera_id     = args.camera_id,
            target_fps    = fps_val,
            display       = not args.no_display,
            max_frames    = args.max_frames,
        )
    )


if __name__ == "__main__":
    main()
