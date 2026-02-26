from __future__ import annotations

import asyncio
import json
import logging
import math
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class FaceCandidate:
    bbox: np.ndarray
    normed_embedding: np.ndarray

# ─── Label taxonomy for keremberke/yolov8m-construction-safety (HuggingFace) ──
# Classes after normalization (lowercase, spaces/hyphens → underscore):
#   hardhat, mask, no_hardhat, no_mask, no_safety_vest,
#   person, safety_cone, safety_vest, machinery, vehicle
# Also covers legacy / alternative PPE datasets with broader label sets.

PERSON_LABELS = {
    "person", "worker", "worker_safe", "worker_unsafe",
    "human", "people",
}

# ── PPE PRESENT (worn / compliant) ────────────────────────────────────────────
HELMET_LABELS = {
    "hardhat", "helmet", "safety_helmet", "hard_hat",
}
VEST_LABELS = {
    "safety_vest", "vest", "hi_vis", "hivis",
    "reflective_vest", "high_visibility_vest",
}
SHOE_LABELS = {
    "safety_shoe", "safety_shoes", "safety_boot", "boot", "steel_toe",
}
SUIT_LABELS = {
    "coverall", "coveralls", "suit", "safety_suit",
    "jumpsuit", "workwear", "ppe_suit",
}
GLOVE_LABELS = {
    "gloves", "glove", "safety_gloves", "protective_gloves",
}
MASK_LABELS = {
    "mask", "face_mask", "respirator", "safety_mask",
}

# ── NO-PPE / VIOLATION labels ─── model directly predicts these ───────────────
# When these are detected near a person bounding-box → direct violation.
NO_HELMET_LABELS = {
    "no_hardhat", "no_helmet", "without_hardhat",
    "no_hard_hat",
}
NO_VEST_LABELS = {
    "no_safety_vest", "no_vest",
    "without_vest",
}
NO_SHOE_LABELS = {
    "no_safety_shoe", "no_boot",
}
NO_GLOVE_LABELS = {
    "no_gloves",
}
NO_MASK_LABELS = {
    "no_mask", "no_face_mask",
}

TOOL_LABELS = {
    "hammer", "drill", "wrench", "saw", "spanner", "screwdriver",
    "angle_grinder", "crowbar", "chisel", "grinder", "cutter",
}

# Objects that are NOT PPE and NOT tools — tracked for scene context only
SCENE_LABELS = {
    "safety_cone", "machinery", "vehicle", "cone",
    # Construction-site-safety dataset additions
    "barricade", "dumpster", "excavators", "safety_net",
    "dump_truck", "mini_van", "truck", "wheel_loader",
}

PENALTY_MAP: dict[str, int] = {
    "no_helmet":                    -15,
    "no_vest":                      -10,
    "no_safety_shoes":               -8,
    "no_gloves":                     -5,
    "no_mask":                       -5,
    "no_suit":                       -8,
    "unsafe_tool_handling":          -6,
    "unauthorized_tool_possession":  -8,
}

# ─────────── HICO-DET / V-COCO HOI action vocabulary ─────────────────────────
# Maps RoboFlow YOLO object label → (active_use_action, carry_action)
# Selection heuristic: tool centroid in upper-60 % of person body → active use.
# Mirrors HICO-DET HOI triplet format: <person, verb, object>.
HICO_HOI_MAP: dict[str, tuple[str, str]] = {
    "hammer":        ("swinging_hammer",    "carrying_hammer"),
    "drill":         ("operating_drill",    "carrying_drill"),
    "wrench":        ("using_wrench",        "carrying_wrench"),
    "saw":           ("sawing",              "carrying_saw"),
    "screwdriver":   ("using_screwdriver",   "carrying_screwdriver"),
    "spanner":       ("using_spanner",       "carrying_spanner"),
    "angle_grinder": ("operating_grinder",   "carrying_grinder"),
    "crowbar":       ("using_crowbar",        "carrying_crowbar"),
    "chisel":        ("chiseling",            "carrying_chisel"),
    "grinder":       ("operating_grinder",   "carrying_grinder"),
    "cutter":        ("cutting",              "carrying_cutter"),
}

# ─────────────────────────────── schemas ──────────────────────────────────────

class BoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x1: float; y1: float; x2: float; y2: float

    @property
    def width(self) -> float:  return max(0.0, self.x2 - self.x1)
    @property
    def height(self) -> float: return max(0.0, self.y2 - self.y1)
    @property
    def area(self) -> float:   return self.width * self.height
    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class Detection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: BoundingBox


class PPEStatus(BaseModel):
    """Per-person PPE compliance snapshot for one frame."""
    model_config = ConfigDict(extra="forbid")
    has_helmet:    bool = False
    has_vest:      bool = False
    has_shoes:     bool = False
    has_gloves:    bool = False
    has_mask:      bool | None = None   # None = not detected by model
    has_suit:      bool = False
    carrying_tool: bool = False
    tool_label:    str | None = None


class AttendanceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    worker_id:      str
    wallet_address: str | None = None
    camera_id:      str
    event:          str            # "check_in" | "presence"
    confidence:     float
    timestamp_utc:  datetime = Field(default_factory=lambda: datetime.now(UTC))


class ActionLabel(BaseModel):
    """HICO-DET / V-COCO style HOI label for a person↔object interaction."""
    model_config = ConfigDict(extra="forbid")
    worker_id:    str                           # identity key or "unknown"
    action:       str                           # e.g. "swinging_hammer"
    object_label: str                           # RoboFlow YOLO class name
    confidence:   float = Field(ge=0.0, le=1.0)
    person_box:   BoundingBox
    object_box:   BoundingBox | None = None


class ViolationEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id:           str       = Field(default_factory=lambda: str(uuid.uuid4()))
    worker_id:          str | None = None
    wallet_address:     str | None = None
    violation_type:     str
    score_delta:        int
    confidence:         float     = Field(ge=0.0, le=1.0)
    camera_id:          str
    timestamp_utc:      datetime  = Field(default_factory=lambda: datetime.now(UTC))
    person_box:         BoundingBox
    related_object_box: BoundingBox | None = None
    ppe_status:         PPEStatus = Field(default_factory=PPEStatus)
    metadata:           dict[str, Any] = Field(default_factory=dict)


class FrameAnalysisResult(BaseModel):
    """Complete output for one processed frame."""
    model_config = ConfigDict(extra="allow")
    camera_id:          str
    frame_id:           str      = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc:      datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_persons:      int = 0
    identified_persons: int = 0
    violations:         list[ViolationEvent]   = Field(default_factory=list)
    attendance_updates: list[AttendanceUpdate] = Field(default_factory=list)
    actions:            list[ActionLabel]       = Field(default_factory=list)
    raw_detections:     list[Detection]        = Field(default_factory=list)


# ─────────────────────────────── config ───────────────────────────────────────

@dataclass(slots=True)
class PipelineConfig:
    yolo_model_path:             str
    insightface_model_name:      str   = "buffalo_l"
    known_embeddings_dir:        str | None = None
    similarity_threshold:        float = 0.45
    carrying_iou_threshold:      float = 0.03
    carrying_centroid_threshold: float = 0.35
    max_inference_workers:       int   = 2
    helmet_iou_threshold:        float = 0.05
    vest_iou_threshold:          float = 0.08
    shoes_iou_threshold:         float = 0.05
    # ── inference performance ─────────────────────────────────────────────
    imgsz:                       int   = 640   # 640 is optimal; was 960 (too slow)
    conf_threshold:              float = 0.20
    iou_threshold:               float = 0.45
    device:                      str   = ""    # "" = auto (GPU if available, else cpu)
    half_precision:              bool  = False  # True only on GPU


# ─────────────────────────────── pipeline ─────────────────────────────────────

class SafetyAIPipeline:

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._infer_lock = asyncio.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, config.max_inference_workers))
        self._known_embeddings: dict[str, np.ndarray] = {}
        self._identity_metadata: dict[str, dict[str, str]] = {}
        self._yolo = None
        self._face_analyzer = None
        self._cv_face_detector = None
        self._cv_face_recognizer = None
        self._face_backend = "none"
        self._load_models()
        self._load_embeddings()

    # ── model loading ──────────────────────────────────────────────────────────

    def _load_models(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "pip install ultralytics opencv-python numpy"
            ) from exc

        # ── auto-select device ─────────────────────────────────────────────────
        if not self.config.device:
            try:
                import torch
                if torch.cuda.is_available():
                    self.config.device = "0"  # first CUDA GPU
                    self.config.half_precision = True
                    LOGGER.info("GPU detected: %s  (using CUDA)", torch.cuda.get_device_name(0))
                else:
                    self.config.device = "cpu"
                    LOGGER.info("No GPU found — using CPU")
            except ImportError:
                self.config.device = "cpu"
        LOGGER.info("Inference device: %s | imgsz: %d", self.config.device, self.config.imgsz)

        self._yolo = YOLO(self.config.yolo_model_path)
        # Warm-up pass so first-frame latency doesn't spike
        import numpy as _np
        dummy = _np.zeros((640, 640, 3), dtype=_np.uint8)
        self._yolo.predict(
            source=dummy,
            conf=self.config.conf_threshold,
            imgsz=self.config.imgsz,
            device=self.config.device,
            verbose=False,
        )
        LOGGER.info("YOLO model loaded and warmed up: %s", self.config.yolo_model_path)
        LOGGER.info("Model classes: %s",
                    {k: v for k, v in (self._yolo.names or {}).items()})

        # InsightFace for attendance (face recognition) with adaptive ONNX Runtime providers.
        try:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis  # type: ignore

            available = set(ort.get_available_providers())
            providers: list[str] = []
            if self.config.device != "cpu":
                for ep in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
                    if ep in available:
                        providers.append(ep)
            if "CPUExecutionProvider" in available:
                providers.append("CPUExecutionProvider")
            if not providers:
                providers = ["CPUExecutionProvider"]

            self._face_analyzer = FaceAnalysis(
                name=self.config.insightface_model_name,
                providers=providers,
            )
            self._face_analyzer.prepare(ctx_id=0 if self.config.device != "cpu" else -1,
                                        det_size=(320, 320))
            LOGGER.info("InsightFace loaded with ONNX providers: %s", providers)
            self._face_backend = "insightface"
        except Exception as exc:
            LOGGER.warning("InsightFace unavailable (%s) — falling back to OpenCV ONNX face backend", exc)
            self._face_analyzer = None
            self._init_opencv_face_backend()

    def _init_opencv_face_backend(self) -> None:
        """
        Fallback face backend that does NOT require insightface package.
        Uses OpenCV ONNX models from OpenCV Zoo:
          - YuNet detector
          - SFace recognizer (128D embedding)
        """
        try:
            model_dir = Path(__file__).parent / "models" / "face_onnx"
            model_dir.mkdir(parents=True, exist_ok=True)

            det_model = model_dir / "face_detection_yunet_2023mar.onnx"
            rec_model = model_dir / "face_recognition_sface_2021dec.onnx"

            if not det_model.exists():
                urllib.request.urlretrieve(
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                    str(det_model),
                )
            if not rec_model.exists():
                urllib.request.urlretrieve(
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
                    str(rec_model),
                )

            self._cv_face_detector = cv2.FaceDetectorYN_create(
                str(det_model),
                "",
                (640, 640),
                score_threshold=0.75,
                nms_threshold=0.3,
                top_k=500,
            )
            self._cv_face_recognizer = cv2.FaceRecognizerSF_create(str(rec_model), "")
            self._face_backend = "opencv_onnx"
            LOGGER.info("OpenCV ONNX face backend loaded (YuNet + SFace)")
        except Exception as exc:
            LOGGER.warning("OpenCV ONNX face backend init failed (%s) — face ID disabled", exc)
            self._cv_face_detector = None
            self._cv_face_recognizer = None
            self._face_backend = "none"

    def _load_embeddings(self) -> None:
        if not self.config.known_embeddings_dir:
            LOGGER.warning("No embeddings dir — face attendance disabled")
            return
        base = Path(self.config.known_embeddings_dir)
        if not base.exists():
            LOGGER.warning("Embeddings dir not found: %s", base)
            return
        for emb_file in base.glob("*.npy"):
            try:
                emb = np.load(emb_file).astype(np.float32)
                if emb.ndim != 1:
                    continue
                emb /= np.linalg.norm(emb) + 1e-8
                key = emb_file.stem
                self._known_embeddings[key] = emb
                meta = emb_file.with_suffix(".json")
                if meta.exists():
                    self._identity_metadata[key] = json.loads(meta.read_text("utf-8"))
            except Exception as exc:
                LOGGER.exception("Failed loading embedding %s: %s", emb_file, exc)
        LOGGER.info("Loaded %d worker embeddings", len(self._known_embeddings))

    # ── public API ─────────────────────────────────────────────────────────────

    async def analyze_frame(self, image_bytes: bytes, camera_id: str) -> FrameAnalysisResult:
        """Accepts JPEG/PNG bytes. Use analyze_frame_direct() for zero-copy from a live camera."""
        frame = self._decode_image(image_bytes)
        return await self.analyze_frame_direct(frame, camera_id)

    async def analyze_frame_direct(
        self, frame: np.ndarray, camera_id: str
    ) -> FrameAnalysisResult:
        """
        Zero-copy path — accepts the raw BGR numpy array straight from cv2.VideoCapture.
        Skips the JPEG encode → decode roundtrip that the bytes-based API requires.
        This is significantly faster in the live-camera loop.
        """
        # Run YOLO and face analysis concurrently using the thread pool
        async with self._infer_lock:
            loop = asyncio.get_running_loop()
            yolo_fut  = loop.run_in_executor(self._pool, self._run_yolo, frame)
            face_fut  = loop.run_in_executor(self._pool, self._run_faces, frame)
            yolo_results, faces = await asyncio.gather(yolo_fut, face_fut)

        detections = self._extract_detections(yolo_results)

        # Log detection breakdown for debugging
        if detections:
            label_counts: dict[str, int] = {}
            for d in detections:
                label_counts[d.label] = label_counts.get(d.label, 0) + 1
            LOGGER.info("Detections (%d): %s", len(detections),
                        {k: v for k, v in sorted(label_counts.items())})

        # Partition detections by class group
        persons     = [d for d in detections if d.label in PERSON_LABELS]
        helmets     = [d for d in detections if d.label in HELMET_LABELS]
        no_helmets  = [d for d in detections if d.label in NO_HELMET_LABELS]
        vests       = [d for d in detections if d.label in VEST_LABELS]
        no_vests    = [d for d in detections if d.label in NO_VEST_LABELS]
        shoes       = [d for d in detections if d.label in SHOE_LABELS]
        no_shoes    = [d for d in detections if d.label in NO_SHOE_LABELS]
        gloves      = [d for d in detections if d.label in GLOVE_LABELS]
        no_gloves   = [d for d in detections if d.label in NO_GLOVE_LABELS]
        masks       = [d for d in detections if d.label in MASK_LABELS]
        no_masks    = [d for d in detections if d.label in NO_MASK_LABELS]
        suits       = [d for d in detections if d.label in SUIT_LABELS]
        tools       = [d for d in detections if d.label in TOOL_LABELS]

        # If the model outputs "NO-Hardhat" as a standalone detection
        # (some Roboflow models USE the no-ppe label AS the person box),
        # promote those to synthetic person detections so they get processed.
        _promoted = set()
        for d in no_helmets + no_vests:
            overlaps_person = any(
                self._iou(d.box, p.box) > 0.20 or self._box_overlap_ratio(d.box, p.box) > 0.30
                for p in persons
            )
            if not overlaps_person:
                persons.append(Detection(
                    label="person",
                    confidence=d.confidence,
                    box=d.box,
                ))
                _promoted.add(id(d))

        identity_map = self._associate_identities(persons, faces)
        result = FrameAnalysisResult(
            camera_id=camera_id,
            total_persons=len(persons),
            identified_persons=len(identity_map),
            raw_detections=detections,
        )

        # Track per-person PPE info for annotation (even compliant ones)
        _person_ppe_map: dict[int, PPEStatus] = {}

        for person in persons:
            identity = identity_map.get(id(person))

            if identity:
                result.attendance_updates.append(AttendanceUpdate(
                    worker_id=identity["worker_id"],
                    wallet_address=identity.get("wallet_address"),
                    camera_id=camera_id,
                    event="presence",
                    confidence=identity["similarity"],
                ))

            # ── PPE status ─────────────────────────────────────────────────────
            # Strategy (in priority order):
            #   1. Model says NO-Hardhat near person  →  VIOLATION (highest confidence)
            #   2. Model says Hardhat near person      →  COMPLIANT
            #   3. Fallback: zone-overlap spatial check

            # Helmet
            direct_no_helmet = self._direct_ppe_overlap(person.box, no_helmets)
            direct_helmet    = self._direct_ppe_overlap(person.box, helmets)
            if direct_no_helmet:
                has_helmet = False
            elif direct_helmet:
                has_helmet = True
            else:
                has_helmet = self._zone_overlap(person.box, helmets,
                                                self.config.helmet_iou_threshold, "head")

            # Vest
            direct_no_vest = self._direct_ppe_overlap(person.box, no_vests)
            direct_vest    = self._direct_ppe_overlap(person.box, vests)
            if direct_no_vest:
                has_vest = False
            elif direct_vest:
                has_vest = True
            else:
                has_vest = self._zone_overlap(person.box, vests,
                                              self.config.vest_iou_threshold, "torso")

            # Shoes
            direct_no_shoe = self._direct_ppe_overlap(person.box, no_shoes)
            direct_shoe    = self._direct_ppe_overlap(person.box, shoes)
            if direct_no_shoe:
                has_shoes = False
            elif direct_shoe:
                has_shoes = True
            else:
                has_shoes = self._zone_overlap(person.box, shoes,
                                               self.config.shoes_iou_threshold, "feet")

            # Gloves
            direct_no_glove = self._direct_ppe_overlap(person.box, no_gloves)
            direct_glove    = self._direct_ppe_overlap(person.box, gloves)
            if direct_no_glove:
                has_gloves = False
            elif direct_glove:
                has_gloves = True
            else:
                has_gloves = False  # default: not detected = not wearing

            # Mask
            direct_no_mask = self._direct_ppe_overlap(person.box, no_masks)
            direct_mask    = self._direct_ppe_overlap(person.box, masks)
            has_mask: bool | None = None  # only flag if model actually detects it
            if direct_no_mask:
                has_mask = False
            elif direct_mask:
                has_mask = True

            # Suit / Coverall
            has_suit = self._direct_ppe_overlap(person.box, suits)

            ppe = PPEStatus(
                has_helmet=has_helmet,
                has_vest=has_vest,
                has_shoes=has_shoes,
                has_gloves=has_gloves if isinstance(has_gloves, bool) else (not direct_no_glove and bool(gloves)),
                has_mask=has_mask,
                has_suit=bool(has_suit),
            )

            # Tool carrying
            for tool in tools:
                if self.detect_carrying_logic(person.box, tool.box):
                    ppe.carrying_tool = True
                    ppe.tool_label = tool.label
                    break

            # Store PPE for every person (used in annotation)
            _person_ppe_map[id(person)] = ppe

            # ── emit violations ──────────────────────────────────────────────────
            if not ppe.has_helmet:
                result.violations.append(self._make_violation(
                    "no_helmet", person, identity, ppe, None,
                    {"reason": "no_hardhat_detected",
                     "direct_detection": direct_no_helmet}, camera_id))

            if not ppe.has_vest:
                result.violations.append(self._make_violation(
                    "no_vest", person, identity, ppe, None,
                    {"reason": "no_vest_detected",
                     "direct_detection": direct_no_vest}, camera_id))

            if not ppe.has_shoes:
                result.violations.append(self._make_violation(
                    "no_safety_shoes", person, identity, ppe, None,
                    {"reason": "no_safety_shoes_detected",
                     "direct_detection": direct_no_shoe}, camera_id))

            if not ppe.has_gloves:
                result.violations.append(self._make_violation(
                    "no_gloves", person, identity, ppe, None,
                    {"reason": "no_gloves_detected",
                     "direct_detection": direct_no_glove}, camera_id))

            if ppe.has_mask is False:
                result.violations.append(self._make_violation(
                    "no_mask", person, identity, ppe, None,
                    {"reason": "no_mask_detected",
                     "direct_detection": direct_no_mask}, camera_id))

            if ppe.carrying_tool:
                vtype = "unsafe_tool_handling" if identity else "unauthorized_tool_possession"
                tool_det = next((t for t in tools if t.label == ppe.tool_label), None)
                result.violations.append(self._make_violation(
                    vtype, person, identity, ppe,
                    tool_det.box if tool_det else None,
                    {"tool": ppe.tool_label}, camera_id))
                if tool_det:
                    result.actions.append(
                        self._classify_action(person, tool_det, identity)
                    )

        # Attach per-person PPE map so annotate_frame can draw all persons
        result._person_data = [
            {
                "box": p.box,
                "ppe": _person_ppe_map.get(id(p)),
                "worker_id": (identity_map.get(id(p), {}) or {}).get("worker_id", "Unknown"),
                "conf": p.confidence,
            }
            for p in persons
        ]

        return result

    # ── carrying / spatial mapping  (HICO-DET / V-COCO logic) ────────────────

    @staticmethod
    def detect_carrying_logic(person_box: BoundingBox, object_box: BoundingBox) -> bool:
        """
        Person is 'carrying' when ANY of three spatial conditions holds:
        1. IoU overlap >= 0.03
        2. Normalised centroid distance <= 0.35
        3. Object sits inside lower 65% of person box with horizontal alignment
        """
        iou = SafetyAIPipeline._iou(person_box, object_box)
        dist = math.dist(person_box.centroid, object_box.centroid)
        norm_dist = dist / (math.hypot(person_box.width, person_box.height) + 1e-6)
        h_overlap = min(person_box.x2, object_box.x2) - max(person_box.x1, object_box.x1)
        v_touch   = object_box.y2 >= (person_box.y1 + person_box.height * 0.35)
        return (
            iou >= 0.03
            or norm_dist <= 0.35
            or (h_overlap > 0 and v_touch and object_box.area < person_box.area * 0.5)
        )

    # ── zone helpers (head / torso / feet) ────────────────────────────────────

    def _zone_overlap(
        self, person: BoundingBox, items: list[Detection],
        threshold: float, zone: str
    ) -> bool:
        if zone == "head":
            z = BoundingBox(
                x1=person.x1 + person.width * 0.15, y1=person.y1,
                x2=person.x2 - person.width * 0.15,
                y2=person.y1 + person.height * 0.25,
            )
        elif zone == "torso":
            z = BoundingBox(
                x1=person.x1 + person.width * 0.05,
                y1=person.y1 + person.height * 0.20,
                x2=person.x2 - person.width * 0.05,
                y2=person.y1 + person.height * 0.70,
            )
        else:  # feet
            z = BoundingBox(
                x1=person.x1, y1=person.y1 + person.height * 0.75,
                x2=person.x2, y2=person.y2,
            )
        return any(self._iou(z, d.box) >= threshold for d in items)

    # ── violation factory ──────────────────────────────────────────────────────

    @staticmethod
    def _make_violation(
        vtype: str, person: Detection,
        identity: dict[str, Any] | None,
        ppe: PPEStatus, tool_box: BoundingBox | None,
        meta: dict[str, Any], camera_id: str,
    ) -> ViolationEvent:
        return ViolationEvent(
            worker_id=identity["worker_id"] if identity else None,
            wallet_address=identity.get("wallet_address") if identity else None,
            violation_type=vtype,
            score_delta=PENALTY_MAP.get(vtype, -5),
            confidence=person.confidence,
            camera_id=camera_id,
            person_box=person.box,
            related_object_box=tool_box,
            ppe_status=ppe,
            metadata=meta,
        )

    # ── HICO-DET action classifier ─────────────────────────────────────────────

    @staticmethod
    def _classify_action(
        person: Detection,
        tool: Detection,
        identity: dict[str, Any] | None,
    ) -> ActionLabel:
        """
        Map (person, tool) detection pair → HICO-DET HOI action label.
        Heuristic: tool centroid in upper 60 % of person height → active use verb;
        otherwise → carry verb.  Falls back to generic 'carrying_<label>'.
        """
        label_key = tool.label.lower().replace("-", "_")
        active_verb, carry_verb = HICO_HOI_MAP.get(
            label_key,
            (f"using_{label_key}", f"carrying_{label_key}"),
        )
        tool_cy      = (tool.box.y1 + tool.box.y2) / 2.0
        person_upper = person.box.y1 + person.box.height * 0.60
        action_str   = active_verb if tool_cy < person_upper else carry_verb
        return ActionLabel(
            worker_id=identity["worker_id"] if identity else "unknown",
            action=action_str,
            object_label=tool.label,
            confidence=tool.confidence,
            person_box=person.box,
            object_box=tool.box,
        )

    # ── frame annotation (draw boxes, PPE status, action labels) ──────────────

    def annotate_frame(
        self, frame: np.ndarray, result: "FrameAnalysisResult",
        raw_detections: list["Detection"] | None = None,
    ) -> np.ndarray:
        """
        Draw bounding boxes, worker IDs, PPE status, HICO-DET action labels,
        and raw PPE object boxes on a copy of *frame*.
        Returns the annotated numpy array (BGR).
        """
        out = frame.copy()
        FONT    = cv2.FONT_HERSHEY_SIMPLEX
        FONT_SM = 0.40
        FONT_MD = 0.52

        # ── colour palette ────────────────────────────────────────────
        RED     = (0,   30, 220)   # violation person box
        GREEN   = (20, 200,  50)   # compliant person box
        ORANGE  = (0,  140, 255)   # warning
        CYAN    = (255, 220,  0)   # HUD / info
        WHITE   = (255, 255, 255)
        LIME    = (0,  255,  80)   # PPE item (worn)
        PINK    = (80,  60, 220)   # NO-PPE item
        BLUE    = (220, 160,  0)   # tools / objects
        GRAY    = (140, 140, 140)
        YELLOW  = (0,  220, 255)   # scene objects

        # Use stored raw_detections from result if not passed directly
        if raw_detections is None:
            raw_detections = getattr(result, "raw_detections", None) or []

        # ── draw all object detection boxes (PPE, NO-PPE, tools, scene) ────
        for d in raw_detections:
            lbl = d.label
            if lbl in PERSON_LABELS:
                continue  # persons drawn separately via violation/compliance logic
            x1, y1 = int(d.box.x1), int(d.box.y1)
            x2, y2 = int(d.box.x2), int(d.box.y2)
            if lbl in NO_HELMET_LABELS | NO_VEST_LABELS | NO_SHOE_LABELS \
                    | NO_GLOVE_LABELS | NO_MASK_LABELS:
                colour = PINK
            elif lbl in HELMET_LABELS | VEST_LABELS | SHOE_LABELS \
                    | GLOVE_LABELS | MASK_LABELS | SUIT_LABELS:
                colour = LIME
            elif lbl in TOOL_LABELS:
                colour = BLUE
            elif lbl in SCENE_LABELS:
                colour = YELLOW
            else:
                colour = GRAY
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
            tag = f"{lbl} {d.confidence:.0%}"
            cv2.putText(out, tag, (x1, max(10, y1 - 4)),
                        FONT, 0.38, colour, 1, cv2.LINE_AA)

        # ── build per-person data from _person_data (includes ALL persons) ──
        person_data_list = getattr(result, "_person_data", None) or []
        # Build violation + action lookup by person box key
        violation_map: dict[tuple[int, ...], list[str]] = {}
        action_map: dict[tuple[int, ...], list[str]] = {}
        obj_box_map: dict[tuple[int, ...], list[BoundingBox]] = {}
        for v in result.violations:
            key = (int(v.person_box.x1), int(v.person_box.y1),
                   int(v.person_box.x2), int(v.person_box.y2))
            violation_map.setdefault(key, []).append(v.violation_type)
            if v.related_object_box:
                obj_box_map.setdefault(key, []).append(v.related_object_box)
        for a in result.actions:
            key = (int(a.person_box.x1), int(a.person_box.y1),
                   int(a.person_box.x2), int(a.person_box.y2))
            action_map.setdefault(key, []).append(a.action)
            if a.object_box:
                obj_box_map.setdefault(key, []).append(a.object_box)

        # ── draw each person (compliant AND violating) ─────────────────
        for pd in person_data_list:
            box = pd["box"]
            x1, y1 = int(box.x1), int(box.y1)
            x2, y2 = int(box.x2), int(box.y2)
            key = (x1, y1, x2, y2)
            violations = violation_map.get(key, [])
            actions    = action_map.get(key, [])
            obj_boxes  = obj_box_map.get(key, [])
            ppe        = pd.get("ppe")
            wid        = pd.get("worker_id", "Unknown")
            conf       = pd.get("conf", 0.0)

            is_violating = len(violations) > 0
            color = RED if is_violating else GREEN
            thickness = 3 if is_violating else 2
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            # Worker ID + confidence above box
            wid_label = f"{wid}  [{conf:.0%}]"
            cv2.putText(out, wid_label, (x1, max(14, y1 - 6)),
                        FONT, FONT_MD, color, 2, cv2.LINE_AA)

            # PPE status strip inside top of person box
            if ppe is not None:
                h_sym = "H:OK" if ppe.has_helmet else "H:NO"
                v_sym = "V:OK" if ppe.has_vest   else "V:NO"
                s_sym = "S:OK" if ppe.has_shoes  else "S:NO"
                g_sym = "G:OK" if ppe.has_gloves else "G:NO"
                m_sym = ("M:OK" if ppe.has_mask else "M:NO") if ppe.has_mask is not None else "M:--"
                t_sym = f" T:{ppe.tool_label}" if ppe.carrying_tool else ""
                strip = f"{h_sym} {v_sym} {s_sym} {g_sym} {m_sym}{t_sym}"
                all_ok = (ppe.has_helmet and ppe.has_vest and ppe.has_shoes
                          and ppe.has_gloves and ppe.has_mask is not False)
                strip_color = GREEN if all_ok else RED
                cv2.putText(out, strip, (x1 + 4, y1 + 16),
                            FONT, FONT_SM, strip_color, 1, cv2.LINE_AA)

            # Violation labels below PPE strip
            for i, vt in enumerate(violations):
                cv2.putText(
                    out, f"! {vt}",
                    (x1 + 4, y1 + 30 + i * 13),
                    FONT, FONT_SM, RED, 1, cv2.LINE_AA,
                )

            # HICO-DET action labels below person box
            for i, act in enumerate(actions):
                cv2.putText(
                    out, f"> {act}",
                    (x1, y2 + 13 + i * 14),
                    FONT, FONT_SM, BLUE, 1, cv2.LINE_AA,
                )

            # Tool bounding boxes
            for ob in obj_boxes:
                ox1, oy1, ox2, oy2 = int(ob.x1), int(ob.y1), int(ob.x2), int(ob.y2)
                cv2.rectangle(out, (ox1, oy1), (ox2, oy2), ORANGE, 2)

        # If no _person_data (backwards compat), fall back to drawing from violations
        if not person_data_list:
            fallback_persons: dict[tuple[int, ...], dict] = {}
            for v in result.violations:
                key = (int(v.person_box.x1), int(v.person_box.y1),
                       int(v.person_box.x2), int(v.person_box.y2))
                if key not in fallback_persons:
                    fallback_persons[key] = {
                        "box": v.person_box, "violations": [], "actions": [],
                        "worker_id": v.worker_id or "Unknown", "ppe": v.ppe_status,
                        "obj_boxes": [], "conf": v.confidence,
                    }
                fallback_persons[key]["violations"].append(v.violation_type)
            for (x1, y1, x2, y2), data in fallback_persons.items():
                cv2.rectangle(out, (x1, y1), (x2, y2), RED, 2)
                cv2.putText(out, f"{data['worker_id']}", (x1, max(14, y1 - 6)),
                            FONT, FONT_MD, RED, 2, cv2.LINE_AA)

        # ── HUD overlay (top-left) ─────────────────────────────────────
        ts_str = result.timestamp_utc.strftime("%Y-%m-%d  %H:%M:%S UTC")
        det_count = len(raw_detections) if raw_detections else 0
        hud = [
            f"cam: {result.camera_id}   {ts_str}",
            f"persons: {result.total_persons}   identified: {result.identified_persons}   detections: {det_count}",
            f"violations: {len(result.violations)}   actions: {len(result.actions)}",
        ]
        # semi-transparent black background strip for readability
        hud_h = 14 + len(hud) * 18
        cv2.rectangle(out, (0, 0), (out.shape[1], hud_h), (0, 0, 0), -1)
        cv2.addWeighted(out[:hud_h, :], 0.6,
                        frame[:hud_h, :], 0.4, 0,
                        out[:hud_h, :])
        for i, line in enumerate(hud):
            cv2.putText(out, line, (8, 16 + i * 18), FONT, FONT_SM, CYAN, 1, cv2.LINE_AA)

        return out

    # ── inference wrappers ─────────────────────────────────────────────────────

    def _run_yolo(self, frame: np.ndarray) -> Any:
        return self._yolo.predict(
            source=frame,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            imgsz=self.config.imgsz,
            device=self.config.device,
            half=self.config.half_precision,
            verbose=False,
            stream=False,
        )

    def _run_faces(self, frame: np.ndarray) -> list[Any]:
        if self._face_backend == "insightface" and self._face_analyzer is not None:
            try:
                return self._face_analyzer.get(frame)
            except Exception as exc:
                LOGGER.debug("InsightFace error (non-fatal): %s", exc)
                return []

        if self._face_backend == "opencv_onnx" and self._cv_face_detector is not None and self._cv_face_recognizer is not None:
            try:
                h, w = frame.shape[:2]
                self._cv_face_detector.setInputSize((w, h))
                _, faces = self._cv_face_detector.detect(frame)
                if faces is None or len(faces) == 0:
                    return []

                out: list[FaceCandidate] = []
                for face in faces:
                    aligned = self._cv_face_recognizer.alignCrop(frame, face)
                    feat = self._cv_face_recognizer.feature(aligned).reshape(-1).astype(np.float32)
                    feat /= (np.linalg.norm(feat) + 1e-8)
                    x, y, fw, fh = face[:4]
                    bbox = np.array([x, y, x + fw, y + fh], dtype=np.float32)
                    out.append(FaceCandidate(bbox=bbox, normed_embedding=feat))
                return out
            except Exception as exc:
                LOGGER.debug("OpenCV ONNX face error (non-fatal): %s", exc)
                return []

        return []

    # ── PPE overlap helpers ───────────────────────────────────────────────

    @staticmethod
    def _direct_ppe_overlap(
        person_box: BoundingBox,
        ppe_detections: list[Detection],
        iou_threshold: float = 0.10,
        overlap_ratio_threshold: float = 0.25,
    ) -> bool:
        """
        Returns True if any PPE detection significantly overlaps the person box.
        Uses both IoU and the "how much of the PPE box is inside the person" ratio.
        """
        for d in ppe_detections:
            if (SafetyAIPipeline._iou(person_box, d.box) >= iou_threshold
                    or SafetyAIPipeline._box_overlap_ratio(d.box, person_box) >= overlap_ratio_threshold):
                return True
        return False

    @staticmethod
    def _box_overlap_ratio(inner: BoundingBox, outer: BoundingBox) -> float:
        """Fraction of *inner* area that sits within *outer* (0..1)."""
        ix1 = max(inner.x1, outer.x1)
        iy1 = max(inner.y1, outer.y1)
        ix2 = min(inner.x2, outer.x2)
        iy2 = min(inner.y2, outer.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        return inter / (inner.area + 1e-6)

    def _extract_detections(self, results: Any) -> list[Detection]:
        if not results:
            return []
        r = results[0]
        out: list[Detection] = []
        for box in r.boxes:
            cls   = int(box.cls.item())
            raw   = str(r.names.get(cls, cls))   # e.g. "NO-Hardhat", "Safety Vest"
            # Normalise: lowercase, collapse spaces/hyphens to underscore
            label = raw.lower().strip().replace(" ", "_").replace("-", "_")
            # Restore key prefixes: "no_hardhat", "no_safety_vest", "no_mask" etc.
            # so the lookup sets (NO_HELMET_LABELS etc.) match correctly.
            conf  = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy.tolist()[0]
            out.append(Detection(
                label=label, confidence=conf,
                box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            ))
        return out

    # ── identity matching ──────────────────────────────────────────────────────

    def _associate_identities(
        self, persons: list[Detection], faces: list[Any]
    ) -> dict[int, dict[str, Any]]:
        result: dict[int, dict[str, Any]] = {}
        if not faces or not self._known_embeddings:
            return result
        for person in persons:
            for face in faces:
                if isinstance(face, dict):
                    bbox_np = face.get("bbox")
                    emb_raw = face.get("normed_embedding")
                else:
                    bbox_np = getattr(face, "bbox", None)
                    emb_raw = getattr(face, "normed_embedding", None)
                if bbox_np is None or emb_raw is None:
                    continue
                fb = BoundingBox(
                    x1=float(bbox_np[0]), y1=float(bbox_np[1]),
                    x2=float(bbox_np[2]), y2=float(bbox_np[3]),
                )
                if not self._box_inside(fb, person.box):
                    continue
                key, sim = self._best_match(np.asarray(emb_raw, dtype=np.float32))
                if key and sim >= self.config.similarity_threshold:
                    meta = self._identity_metadata.get(key, {})
                    result[id(person)] = {
                        "worker_id": meta.get("worker_id", key),
                        "wallet_address": meta.get("wallet_address", ""),
                        "similarity": sim,
                    }
                    break
        return result

    def _best_match(self, emb: np.ndarray) -> tuple[str | None, float]:
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        best_key, best_score = None, -1.0
        for key, known in self._known_embeddings.items():
            s = float(np.dot(emb, known))
            if s > best_score:
                best_score, best_key = s, key
        return best_key, best_score

    # ── static geometry ────────────────────────────────────────────────────────

    @staticmethod
    def _iou(a: BoundingBox, b: BoundingBox) -> float:
        ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
        ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = a.area + b.area - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _box_inside(inner: BoundingBox, outer: BoundingBox) -> bool:
        return (
            inner.x1 >= outer.x1 and inner.y1 >= outer.y1
            and inner.x2 <= outer.x2 and inner.y2 <= outer.y2
        )

    @staticmethod
    def _decode_image(image_bytes: bytes) -> np.ndarray:
        if not image_bytes:
            raise ValueError("Empty image payload")
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode image bytes")
        return frame
