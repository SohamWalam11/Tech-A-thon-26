from __future__ import annotations

import asyncio
import json
import logging
import math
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

# ─────────────────────── label taxonomy (RoboFlow PPE + HICO-DET) ─────────────
PERSON_LABELS = {"person", "worker", "worker-safe", "worker-unsafe"}
HELMET_LABELS = {"helmet", "hardhat", "safety-helmet", "safety_helmet", "hard-hat", "hard_hat"}
VEST_LABELS   = {"vest", "safety-vest", "safety_vest", "hi-vis", "hivis",
                 "reflective-vest", "reflective_vest"}
SHOE_LABELS   = {"safety-shoe", "safety_shoe", "boot", "safety-boot", "safety_boot", "steel-toe"}
TOOL_LABELS   = {"hammer", "drill", "wrench", "saw", "spanner", "screwdriver",
                 "angle_grinder", "angle-grinder", "crowbar", "chisel", "grinder", "cutter"}

PENALTY_MAP: dict[str, int] = {
    "no_helmet":                    -15,
    "no_vest":                      -10,
    "no_safety_shoes":               -8,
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
    "angle-grinder": ("operating_grinder",   "carrying_grinder"),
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
    model_config = ConfigDict(extra="forbid")
    camera_id:          str
    frame_id:           str      = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc:      datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_persons:      int = 0
    identified_persons: int = 0
    violations:         list[ViolationEvent]   = Field(default_factory=list)
    attendance_updates: list[AttendanceUpdate] = Field(default_factory=list)
    actions:            list[ActionLabel]       = Field(default_factory=list)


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
        self._load_models()
        self._load_embeddings()

    # ── model loading ──────────────────────────────────────────────────────────

    def _load_models(self) -> None:
        try:
            from insightface.app import FaceAnalysis
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "pip install ultralytics insightface opencv-python-headless"
            ) from exc
        self._yolo = YOLO(self.config.yolo_model_path)
        self._face_analyzer = FaceAnalysis(
            name=self.config.insightface_model_name,
            providers=["CPUExecutionProvider"],
        )
        self._face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
        LOGGER.info("AI models loaded: YOLO + InsightFace")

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
        frame = self._decode_image(image_bytes)
        async with self._infer_lock:
            loop = asyncio.get_running_loop()
            yolo_results = await loop.run_in_executor(self._pool, self._run_yolo, frame)
            faces        = await loop.run_in_executor(self._pool, self._run_faces, frame)

        detections = self._extract_detections(yolo_results)
        persons = [d for d in detections if d.label in PERSON_LABELS]
        helmets = [d for d in detections if d.label in HELMET_LABELS]
        vests   = [d for d in detections if d.label in VEST_LABELS]
        shoes   = [d for d in detections if d.label in SHOE_LABELS]
        tools   = [d for d in detections if d.label in TOOL_LABELS]

        identity_map = self._associate_identities(persons, faces)
        result = FrameAnalysisResult(
            camera_id=camera_id,
            total_persons=len(persons),
            identified_persons=len(identity_map),
        )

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

            ppe = PPEStatus(
                has_helmet=self._zone_overlap(person.box, helmets, self.config.helmet_iou_threshold, "head"),
                has_vest=self._zone_overlap(person.box, vests, self.config.vest_iou_threshold, "torso"),
                has_shoes=self._zone_overlap(person.box, shoes, self.config.shoes_iou_threshold, "feet"),
            )
            for tool in tools:
                if self.detect_carrying_logic(person.box, tool.box):
                    ppe.carrying_tool = True
                    ppe.tool_label = tool.label
                    break

            if not ppe.has_helmet:
                result.violations.append(self._make_violation(
                    "no_helmet", person, identity, ppe, None,
                    {"reason": "helmet_not_detected"}, camera_id))
            if not ppe.has_vest:
                result.violations.append(self._make_violation(
                    "no_vest", person, identity, ppe, None,
                    {"reason": "vest_not_detected"}, camera_id))
            if not ppe.has_shoes:
                result.violations.append(self._make_violation(
                    "no_safety_shoes", person, identity, ppe, None,
                    {"reason": "safety_shoes_not_detected"}, camera_id))
            if ppe.carrying_tool:
                vtype = "unsafe_tool_handling" if identity else "unauthorized_tool_possession"
                tool_det = next((t for t in tools if t.label == ppe.tool_label), None)
                result.violations.append(self._make_violation(
                    vtype, person, identity, ppe,
                    tool_det.box if tool_det else None,
                    {"tool": ppe.tool_label}, camera_id))
                # Emit HICO-DET / V-COCO action label for this interaction
                if tool_det:
                    result.actions.append(
                        self._classify_action(person, tool_det, identity)
                    )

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
        self, frame: np.ndarray, result: "FrameAnalysisResult"
    ) -> np.ndarray:
        """
        Draw bounding boxes, worker IDs, PPE status strips,
        HICO-DET action labels, and object boxes on a copy of *frame*.
        Returns the annotated numpy array (BGR).
        """
        out = frame.copy()
        FONT      = cv2.FONT_HERSHEY_SIMPLEX
        FONT_SM   = 0.42
        FONT_MD   = 0.52
        CLR_RED   = (0,  30, 220)    # non-compliant person
        CLR_GREEN = (20, 200, 50)    # compliant / action boxes
        CLR_OBJ   = (0,  200, 255)   # object / tool box
        CLR_WHITE = (255, 255, 255)
        CLR_CYAN  = (255, 220,  0)   # HUD overlay

        # ── collect unique person entries ──────────────────────────────────────
        # key = integer (x1,y1,x2,y2) tuple for deduplication across violations
        persons: dict[tuple[int, ...], dict[str, Any]] = {}

        for v in result.violations:
            key = (
                int(v.person_box.x1), int(v.person_box.y1),
                int(v.person_box.x2), int(v.person_box.y2),
            )
            if key not in persons:
                persons[key] = {
                    "box":        v.person_box,
                    "violations": [],
                    "actions":    [],
                    "worker_id":  v.worker_id or "Unknown",
                    "ppe":        v.ppe_status,
                    "obj_boxes":  [],
                }
            persons[key]["violations"].append(v.violation_type)
            if v.related_object_box:
                persons[key]["obj_boxes"].append(v.related_object_box)

        for a in result.actions:
            key = (
                int(a.person_box.x1), int(a.person_box.y1),
                int(a.person_box.x2), int(a.person_box.y2),
            )
            if key not in persons:
                persons[key] = {
                    "box":        a.person_box,
                    "violations": [],
                    "actions":    [],
                    "worker_id":  a.worker_id or "Unknown",
                    "ppe":        None,
                    "obj_boxes":  [],
                }
            persons[key]["actions"].append(a.action)
            if a.object_box:
                persons[key]["obj_boxes"].append(a.object_box)

        # ── draw each person ───────────────────────────────────────────────────
        for (x1, y1, x2, y2), data in persons.items():
            color = CLR_RED if data["violations"] else CLR_GREEN
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            # Worker ID above box
            lbl = data["worker_id"]
            cv2.putText(out, lbl, (x1, max(12, y1 - 6)), FONT, FONT_MD, color, 2, cv2.LINE_AA)

            # PPE status strip just inside top of box
            ppe = data["ppe"]
            if ppe is not None:
                h_sym = "H:OK" if ppe.has_helmet else "H:!!"
                v_sym = "V:OK" if ppe.has_vest   else "V:!!"
                s_sym = "S:OK" if ppe.has_shoes  else "S:!!"
                t_sym = f"tool:{ppe.tool_label}" if ppe.carrying_tool else ""
                strip = f"{h_sym}  {v_sym}  {s_sym}  {t_sym}".strip()
                cv2.putText(out, strip, (x1 + 4, y1 + 16), FONT, FONT_SM, CLR_WHITE, 1, cv2.LINE_AA)

            # Violation labels below PPE strip
            for i, vt in enumerate(data["violations"]):
                cv2.putText(
                    out, f"! {vt}",
                    (x1 + 4, y1 + 32 + i * 14),
                    FONT, FONT_SM, CLR_RED, 1, cv2.LINE_AA,
                )

            # HICO-DET action labels below the person box
            for i, act in enumerate(data["actions"]):
                cv2.putText(
                    out, f"> {act}",
                    (x1, y2 + 14 + i * 15),
                    FONT, FONT_SM, CLR_OBJ, 1, cv2.LINE_AA,
                )

            # Object / tool bounding boxes
            for ob in data["obj_boxes"]:
                ox1, oy1, ox2, oy2 = int(ob.x1), int(ob.y1), int(ob.x2), int(ob.y2)
                cv2.rectangle(out, (ox1, oy1), (ox2, oy2), CLR_OBJ, 1)

        # ── HUD overlay (top-left) ─────────────────────────────────────────────
        ts_str = result.timestamp_utc.strftime("%Y-%m-%d  %H:%M:%S UTC")
        hud = [
            f"cam: {result.camera_id}   {ts_str}",
            f"persons: {result.total_persons}   identified: {result.identified_persons}",
            f"violations: {len(result.violations)}   actions: {len(result.actions)}",
        ]
        for i, line in enumerate(hud):
            cv2.putText(out, line, (8, 18 + i * 18), FONT, FONT_SM, CLR_CYAN, 1, cv2.LINE_AA)

        return out

    # ── inference wrappers ─────────────────────────────────────────────────────

    def _run_yolo(self, frame: np.ndarray) -> Any:
        return self._yolo.predict(
            source=frame, conf=0.30, iou=0.45,
            imgsz=960, verbose=False, device="cpu",
        )

    def _run_faces(self, frame: np.ndarray) -> list[Any]:
        return self._face_analyzer.get(frame)

    def _extract_detections(self, results: Any) -> list[Detection]:
        if not results:
            return []
        r = results[0]
        out: list[Detection] = []
        for box in r.boxes:
            cls   = int(box.cls.item())
            label = str(r.names.get(cls, cls)).lower().replace(" ", "_")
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
