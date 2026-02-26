from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from datetime import UTC, datetime
from functools import lru_cache
from typing import Annotated, Any

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from supabase import Client, create_client
from web3 import Web3
import web3.contract

from ai_logic import AttendanceUpdate, FrameAnalysisResult, PipelineConfig, SafetyAIPipeline, ViolationEvent

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    api_title: str = "Digital Twin Safety Backend"
    api_version: str = "1.0.0"

    supabase_url: str
    supabase_service_key: str
    supabase_bucket: str = "safety-evidence"

    yolo_model_path: str
    insightface_model_name: str = "buffalo_l"
    known_embeddings_dir: str | None = None

    polygon_rpc_url: str
    polygon_chain_id: int = 137
    safety_contract_address: str
    safety_contract_abi_json: str | None = None
    safety_contract_abi_path: str | None = None
    backend_wallet_address: str
    backend_wallet_private_key: str


class ProcessedViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    violation_type: str
    score_delta: int
    worker_id: str | None
    wallet_address: str | None
    evidence_url: str | None = None
    hash_sha256: str


class ProcessFrameResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    processed_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    violations_count: int
    violations: list[ProcessedViolation]


class SupabaseSafetyRepository:
    def __init__(self, client: Client, bucket: str) -> None:
        self.client = client
        self.bucket = bucket

    async def upload_evidence(self, path: str, content: bytes, content_type: str) -> str:
        def _upload() -> str:
            self.client.storage.from_(self.bucket).upload(
                path=path,
                file=content,
                file_options={"content-type": content_type, "upsert": "true"},
            )
            return self.client.storage.from_(self.bucket).get_public_url(path)

        return await asyncio.to_thread(_upload)

    async def log_violation(self, payload: dict[str, Any]) -> None:
        def _insert() -> None:
            self.client.table("safety_logs").insert(payload).execute()

        await asyncio.to_thread(_insert)


class BlockchainService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._tx_lock = threading.Lock()
        self.web3 = Web3(Web3.HTTPProvider(settings.polygon_rpc_url, request_kwargs={"timeout": 20}))
        if not self.web3.is_connected():
            raise RuntimeError("Web3 provider connection failed")

        checksum_address = Web3.to_checksum_address(settings.safety_contract_address)
        abi = self._load_contract_abi(settings)
        self.contract: web3.contract.Contract = self.web3.eth.contract(address=checksum_address, abi=abi)

    @staticmethod
    def _load_contract_abi(settings: Settings) -> list[dict[str, Any]]:
        if settings.safety_contract_abi_json:
            try:
                return json.loads(settings.safety_contract_abi_json)
            except json.JSONDecodeError as exc:
                raise RuntimeError("Invalid SAFETY_CONTRACT_ABI_JSON") from exc

        if settings.safety_contract_abi_path:
            try:
                with open(settings.safety_contract_abi_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            except OSError as exc:
                raise RuntimeError("Unable to read SAFETY_CONTRACT_ABI_PATH") from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError("Invalid JSON at SAFETY_CONTRACT_ABI_PATH") from exc

            if isinstance(raw, list):
                return raw
            if isinstance(raw, dict) and "abi" in raw and isinstance(raw["abi"], list):
                return raw["abi"]
            raise RuntimeError("SAFETY_CONTRACT_ABI_PATH JSON must be ABI array or artifact with abi field")

        raise RuntimeError("Provide SAFETY_CONTRACT_ABI_JSON or SAFETY_CONTRACT_ABI_PATH")

    def anchor_violation_hash(self, violation_payload: dict[str, Any]) -> str:
        worker_wallet = violation_payload.get("wallet_address")
        if not worker_wallet:
            worker_wallet = self.settings.backend_wallet_address

        worker_wallet = Web3.to_checksum_address(worker_wallet)
        sender = Web3.to_checksum_address(self.settings.backend_wallet_address)

        encoded_payload = json.dumps(violation_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        timestamp = int(time.time())

        with self._tx_lock:
            nonce = self.web3.eth.get_transaction_count(sender, "pending")
            tx = self.contract.functions.logViolation(encoded_payload, worker_wallet, timestamp).build_transaction(
                {
                    "from": sender,
                    "chainId": self.settings.polygon_chain_id,
                    "nonce": nonce,
                }
            )

            try:
                gas_estimate = self.web3.eth.estimate_gas(tx)
                tx["gas"] = int(gas_estimate * 1.2)
            except Exception:
                tx["gas"] = 400_000

            latest_block = self.web3.eth.get_block("latest")
            base_fee = latest_block.get("baseFeePerGas") or self.web3.eth.gas_price
            priority_fee = self.web3.to_wei(30, "gwei")
            tx["maxPriorityFeePerGas"] = priority_fee
            tx["maxFeePerGas"] = int(base_fee * 2 + priority_fee)

            signed_tx = self.web3.eth.account.sign_transaction(tx, private_key=self.settings.backend_wallet_private_key)
            tx_hash = self.web3.eth.send_raw_transaction(signed_tx.raw_transaction)

        return tx_hash.hex()


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_ai_pipeline() -> SafetyAIPipeline:
    settings = get_settings()
    config = PipelineConfig(
        yolo_model_path=settings.yolo_model_path,
        insightface_model_name=settings.insightface_model_name,
        known_embeddings_dir=settings.known_embeddings_dir,
    )
    return SafetyAIPipeline(config=config)


@lru_cache
def get_supabase_client() -> Client:
    settings = get_settings()
    return create_client(settings.supabase_url, settings.supabase_service_key)


@lru_cache
def get_repo() -> SupabaseSafetyRepository:
    settings = get_settings()
    return SupabaseSafetyRepository(client=get_supabase_client(), bucket=settings.supabase_bucket)


@lru_cache
def get_blockchain_service() -> BlockchainService:
    return BlockchainService(get_settings())


app = FastAPI(title=get_settings().api_title, version=get_settings().api_version)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/process_frame", response_model=ProcessFrameResponse)
async def process_frame(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    camera_id: str = Form(...),
    ai: Annotated[SafetyAIPipeline, Depends(get_ai_pipeline)] = Depends(get_ai_pipeline),
    repo: Annotated[SupabaseSafetyRepository, Depends(get_repo)] = Depends(get_repo),
    blockchain: Annotated[BlockchainService, Depends(get_blockchain_service)] = Depends(get_blockchain_service),
) -> ProcessFrameResponse:
    try:
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Image payload is empty")

        if (image.content_type or "").lower() not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status_code=415, detail="Unsupported image type")

        result: FrameAnalysisResult = await ai.analyze_frame(image_bytes=image_bytes, camera_id=camera_id)
        violations = result.violations
        attendance_updates = result.attendance_updates

        # Log attendance events to Supabase in background
        for att_update in attendance_updates:
            background_tasks.add_task(_log_attendance_event, repo, att_update, camera_id)

        if not violations:
            return ProcessFrameResponse(violations_count=0, violations=[])

        processed: list[ProcessedViolation] = []

        for violation in violations:
            evidence_key = (
                f"{camera_id}/"
                f"{violation.timestamp_utc.strftime('%Y/%m/%d')}/"
                f"{violation.event_id}.jpg"
            )

            evidence_url: str | None = None
            try:
                evidence_url = await repo.upload_evidence(evidence_key, image_bytes, image.content_type)
            except Exception as storage_exc:
                LOGGER.exception("Evidence upload failed for event %s: %s", violation.event_id, storage_exc)

            violation_payload = _build_violation_payload(violation, evidence_key, evidence_url)
            violation_hash = hashlib.sha256(
                json.dumps(violation_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            violation_payload["hash_sha256"] = violation_hash

            try:
                await repo.log_violation(violation_payload)
            except Exception as db_exc:
                LOGGER.exception("DB insert failed for event %s: %s", violation.event_id, db_exc)
                raise HTTPException(status_code=502, detail="Failed to persist violation log") from db_exc

            background_tasks.add_task(_safe_anchor_on_chain, blockchain, violation_payload)

            processed.append(
                ProcessedViolation(
                    event_id=violation.event_id,
                    violation_type=violation.violation_type,
                    score_delta=violation.score_delta,
                    worker_id=violation.worker_id,
                    wallet_address=violation.wallet_address,
                    evidence_url=evidence_url,
                    hash_sha256=violation_hash,
                )
            )

        return ProcessFrameResponse(violations_count=len(processed), violations=processed)

    except ValidationError as validation_exc:
        raise HTTPException(status_code=422, detail=str(validation_exc)) from validation_exc
    except ValueError as value_exc:
        raise HTTPException(status_code=400, detail=str(value_exc)) from value_exc
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Unhandled /process_frame error: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc


def _log_attendance_event(repo: SupabaseSafetyRepository, update: AttendanceUpdate, camera_id: str) -> None:
    """Persist an attendance event to Supabase (fire-and-forget background task)."""
    import asyncio

    payload: dict[str, Any] = {
        "event_id": f"att_{update.worker_id}_{int(time.time())}",
        "worker_id": update.worker_id,
        "camera_id": camera_id,
        "event_type": update.event,
        "confidence": update.confidence,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "metadata": {},
    }
    try:
        asyncio.run(repo.log_violation(payload))  # reuses same table; event_type differentiates rows
    except Exception as exc:
        LOGGER.exception("Attendance log failed for worker %s: %s", update.worker_id, exc)


def _safe_anchor_on_chain(blockchain: BlockchainService, violation_payload: dict[str, Any]) -> None:
    try:
        tx_hash = blockchain.anchor_violation_hash(violation_payload)
        LOGGER.info("Violation anchored on-chain. event_id=%s tx_hash=%s", violation_payload.get("event_id"), tx_hash)
    except Exception as exc:
        LOGGER.exception(
            "On-chain anchor failed for event_id=%s: %s",
            violation_payload.get("event_id"),
            exc,
        )


def _build_violation_payload(
    violation: ViolationEvent,
    evidence_path: str,
    evidence_url: str | None,
) -> dict[str, Any]:
    return {
        "event_id": violation.event_id,
        "worker_id": violation.worker_id,
        "wallet_address": violation.wallet_address,
        "violation_type": violation.violation_type,
        "score_delta": violation.score_delta,
        "confidence": violation.confidence,
        "camera_id": violation.camera_id,
        "timestamp_utc": violation.timestamp_utc.isoformat(),
        "person_box": violation.person_box.model_dump(mode="json"),
        "related_object_box": violation.related_object_box.model_dump(mode="json")
        if violation.related_object_box
        else None,
        "metadata": violation.metadata,
        "evidence_path": evidence_path,
        "evidence_url": evidence_url,
    }
