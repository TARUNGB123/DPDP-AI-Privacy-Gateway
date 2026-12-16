"""FastAPI backend for the AI-Powered Privacy Gateway for Enterprise LLMs."""

import time
import uuid
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.audit import AuditLogger
from backend.detector import LocalPIIDetector, verify_no_pii_leakage
from backend.llm_service import GeminiLLMProvider, LLMGatewayService, LLMServiceError, build_prompt
from backend.masker import mask_entities
from backend.metrics import evaluate_synthetic_dataset
from backend.policies import PURPOSES, PolicyEngine
from backend.recognizers import SUPPORTED_ENTITY_TYPES
from backend.reinserter import reinsert_placeholders

load_dotenv()

app = FastAPI(
    title="DPDP-Ready AI Privacy Gateway",
    description="Enterprise LLM Privacy Gateway with local Indian PII detection, masking, policy enforcement, and local reinsertion.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared singletons (can be overridden in tests via app.state)
detector = LocalPIIDetector()
policy_engine = PolicyEngine()
audit_logger = AuditLogger()
llm_service = LLMGatewayService()
_cached_eval_metrics: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to scan locally for PII.")
    score_threshold: float = Field(0.45, ge=0.0, le=1.0)


class MaskRequest(BaseModel):
    text: str = Field(..., min_length=1)
    mode: str = Field("placeholder", pattern="^(placeholder|format_preserving)$")
    purpose: Optional[str] = None


class ProcessRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Original enterprise document text.")
    document_type: str = Field("Loan Application", description="Document category.")
    purpose: str = Field("Loan processing", description="DPDP processing purpose.")
    task: str = Field("Summarize", pattern="^(Summarize|Extract)$")
    masking_mode: str = Field(
        "placeholder",
        pattern="^(placeholder|format_preserving)$",
        description="Ordinary typed placeholders or format-preserving tokenization.",
    )


class PolicyUpdateRequest(BaseModel):
    rules: Dict[str, str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Return service health, local NER readiness, and LLM configuration status."""
    gemini_configured = (
        isinstance(llm_service.primary, GeminiLLMProvider)
        and llm_service.primary.is_configured()
    )
    return {
        "status": "healthy",
        "spacy_available": detector.spacy_available,
        "spacy_model": detector.spacy_model,
        "detector_status": detector.model_status_message,
        "supported_entities": SUPPORTED_ENTITY_TYPES,
        "supported_purposes": PURPOSES,
        "gemini_configured": gemini_configured,
        "local_fallback_enabled": llm_service.enable_fallback,
    }


@app.post("/api/detect")
def detect_pii(req: DetectRequest) -> Dict[str, Any]:
    """Detect PII locally using Microsoft Presidio, spaCy NER, and Indian recognizers."""
    t0 = time.perf_counter()
    entities = detector.detect(req.text, score_threshold=req.score_threshold)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "entity_count": len(entities),
        "entity_types": sorted({e.entity_type for e in entities}),
        "entities": [
            {
                "entity_type": e.entity_type,
                "text": e.text,
                "start": e.start,
                "end": e.end,
                "score": e.score,
                "source": e.source,
            }
            for e in entities
        ],
        "latency_ms": latency_ms,
    }


@app.post("/api/mask")
def mask_pii(req: MaskRequest) -> Dict[str, Any]:
    """Detect and mask PII locally without calling any external LLM."""
    t0 = time.perf_counter()
    entities = detector.detect(req.text)
    entity_actions: Optional[Dict[str, str]] = None
    if req.purpose:
        try:
            is_blocked, blocked_types, entity_actions = policy_engine.evaluate(
                req.purpose, entities
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if is_blocked:
            return {
                "status": "BLOCKED_BY_POLICY",
                "blocked_entity_types": blocked_types,
                "sanitized_text": "",
                "mapping": {},
                "entity_counts": {},
                "mode": req.masking_mode if hasattr(req, "masking_mode") else req.mode,
            }

    mask_res = mask_entities(
        req.text,
        entities,
        mode=req.mode,
        entity_actions=entity_actions,
    )
    is_safe, leaked = verify_no_pii_leakage(
        mask_res.sanitized_text,
        entities,
        mask_res.mapping,
        entity_actions=entity_actions,
        masking_mode=req.mode,
        detector=detector,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "MASKED" if is_safe else "BLOCKED_LEAKAGE",
        "sanitized_text": mask_res.sanitized_text,
        "mapping": mask_res.mapping,
        "entity_counts": mask_res.entity_counts,
        "masked_entities": mask_res.masked_entities,
        "mode": mask_res.mode,
        "security_verified": is_safe,
        "leaked_items": leaked,
        "latency_ms": latency_ms,
    }


@app.post("/api/process")
def process_document(req: ProcessRequest) -> Any:
    """
    Execute the complete DPDP Privacy Gateway pipeline:
    Input -> Detect -> Classify -> Policy Check -> Mask -> Leakage Check
    -> Forward sanitized text -> Receive response -> Reinsert locally -> Audit.
    """
    t0 = time.perf_counter()
    request_id = str(uuid.uuid4())

    # 1. Local PII Detection & Classification
    entities = detector.detect(req.text)
    detected_types = sorted({e.entity_type for e in entities})

    # 2. Purpose-Based Policy Check
    try:
        is_blocked, blocked_types, entity_actions = policy_engine.evaluate(
            req.purpose, entities
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Always mask for safe audit preview (never log raw PII)
    safe_mask_res = mask_entities(
        req.text,
        entities,
        mode=req.masking_mode,
        entity_actions={t: "mask" for t in SUPPORTED_ENTITY_TYPES}
        if is_blocked
        else entity_actions,
    )

    if is_blocked:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reason = (
            f"Purpose '{req.purpose}' prohibits transmitting entity types: "
            f"{', '.join(blocked_types)}"
        )
        audit_logger.log_event(
            request_id=request_id,
            document_type=req.document_type,
            purpose=req.purpose,
            task=req.task,
            masking_mode=req.masking_mode,
            entity_types=detected_types,
            entities_detected=len(entities),
            entities_masked=0,
            leakage_count=0,
            reinsertion_accuracy=1.0,
            latency_ms=latency_ms,
            status="BLOCKED_BY_POLICY",
            llm_provider="none",
            sanitized_payload="[BLOCKED BY PRIVACY POLICY - NOT TRANSMITTED]",
            blocked_reason=reason,
        )
        return {
            "request_id": request_id,
            "status": "BLOCKED_BY_POLICY",
            "blocked_reason": reason,
            "blocked_entity_types": blocked_types,
            "original_text": req.text,
            "sanitized_text": safe_mask_res.sanitized_text,
            "outbound_payload": "",
            "llm_raw_response": "",
            "final_response": "",
            "detected_entities": [
                {
                    "entity_type": e.entity_type,
                    "score": e.score,
                    "source": e.source,
                }
                for e in entities
            ],
            "detected_entity_types": detected_types,
            "placeholder_mapping_status": {
                "total_placeholders": 0,
                "placeholders": [],
                "mode": req.masking_mode,
            },
            "security_verification": {
                "passed": True,
                "leakage_count": 0,
                "leaked_items": [],
                "message": "Request blocked locally by DPDP purpose policy before external transmission.",
            },
            "reinsertion_status": {
                "accuracy": 1.0,
                "restored_placeholders": [],
                "missing_placeholders": [],
                "unknown_placeholders": [],
            },
            "llm_provider": "none",
            "latency_ms": latency_ms,
        }

    # 3. Leakage Verification Gate (before any external API call)
    is_safe, leaked_items = verify_no_pii_leakage(
        safe_mask_res.sanitized_text,
        entities,
        safe_mask_res.mapping,
        entity_actions=entity_actions,
        masking_mode=req.masking_mode,
        detector=detector,
    )

    if not is_safe:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        reason = f"Outbound leakage check failed; raw PII detected: {', '.join(leaked_items)}"
        audit_logger.log_event(
            request_id=request_id,
            document_type=req.document_type,
            purpose=req.purpose,
            task=req.task,
            masking_mode=req.masking_mode,
            entity_types=detected_types,
            entities_detected=len(entities),
            entities_masked=len(safe_mask_res.masked_entities),
            leakage_count=len(leaked_items),
            reinsertion_accuracy=0.0,
            latency_ms=latency_ms,
            status="BLOCKED_LEAKAGE",
            llm_provider="none",
            sanitized_payload="[BLOCKED BY LEAKAGE GATE - NOT TRANSMITTED]",
            blocked_reason=reason,
        )
        return JSONResponse(
            status_code=400,
            content={
                "request_id": request_id,
                "status": "BLOCKED_LEAKAGE",
                "blocked_reason": reason,
                "security_verification": {
                    "passed": False,
                    "leakage_count": len(leaked_items),
                    "leaked_items": leaked_items,
                    "message": "Outbound transmission blocked because raw PII remained in sanitized payload.",
                },
                "latency_ms": latency_ms,
            },
        )

    # 4. Forward ONLY sanitized text to Gemini (or configured fallback)
    outbound_preview = build_prompt(safe_mask_res.sanitized_text, req.task, req.document_type)
    try:
        llm_res = llm_service.generate(
            safe_mask_res.sanitized_text, req.task, req.document_type
        )
    except LLMServiceError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit_logger.log_event(
            request_id=request_id,
            document_type=req.document_type,
            purpose=req.purpose,
            task=req.task,
            masking_mode=req.masking_mode,
            entity_types=detected_types,
            entities_detected=len(entities),
            entities_masked=len(safe_mask_res.masked_entities),
            leakage_count=0,
            reinsertion_accuracy=0.0,
            latency_ms=latency_ms,
            status="LLM_ERROR",
            llm_provider="google-genai",
            sanitized_payload=outbound_preview,
            blocked_reason=str(exc),
        )
        return JSONResponse(
            status_code=503,
            content={
                "request_id": request_id,
                "status": "LLM_ERROR",
                "error": str(exc),
                "original_text": req.text,
                "sanitized_text": safe_mask_res.sanitized_text,
                "outbound_payload": outbound_preview,
                "detected_entity_types": detected_types,
                "placeholder_mapping_status": {
                    "total_placeholders": len(safe_mask_res.mapping),
                    "placeholders": list(safe_mask_res.mapping.keys()),
                    "mode": req.masking_mode,
                },
                "security_verification": {
                    "passed": True,
                    "leakage_count": 0,
                    "leaked_items": [],
                    "message": "Sanitized payload verified leak-free; external LLM call failed.",
                },
                "latency_ms": latency_ms,
            },
        )

    # 5. Local Reinsertion
    reinsert_res = reinsert_placeholders(llm_res.text, safe_mask_res.mapping)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 6. Audit Log (strictly NO raw PII or mapping stored)
    audit_logger.log_event(
        request_id=request_id,
        document_type=req.document_type,
        purpose=req.purpose,
        task=req.task,
        masking_mode=req.masking_mode,
        entity_types=detected_types,
        entities_detected=len(entities),
        entities_masked=len(safe_mask_res.masked_entities),
        leakage_count=0,
        reinsertion_accuracy=reinsert_res.reinsertion_accuracy,
        latency_ms=latency_ms,
        status="SUCCESS",
        llm_provider=f"{llm_res.provider}:{llm_res.model}",
        sanitized_payload=llm_res.outbound_payload,
    )

    return {
        "request_id": request_id,
        "status": "SUCCESS",
        "original_text": req.text,
        "sanitized_text": safe_mask_res.sanitized_text,
        "outbound_payload": llm_res.outbound_payload,
        "llm_raw_response": llm_res.text,
        "final_response": reinsert_res.restored_text,
        "detected_entities": [
            {
                "entity_type": e.entity_type,
                "score": e.score,
                "source": e.source,
            }
            for e in entities
        ],
        "detected_entity_types": detected_types,
        "placeholder_mapping_status": {
            "total_placeholders": len(safe_mask_res.mapping),
            "placeholders": list(safe_mask_res.mapping.keys()),
            "entity_counts": safe_mask_res.entity_counts,
            "mode": req.masking_mode,
        },
        "security_verification": {
            "passed": True,
            "leakage_count": 0,
            "leaked_items": [],
            "message": "Zero raw PII detected in outbound payload. Local mapping never left gateway.",
        },
        "reinsertion_status": {
            "accuracy": reinsert_res.reinsertion_accuracy,
            "restored_placeholders": reinsert_res.restored_placeholders,
            "missing_placeholders": reinsert_res.missing_placeholders,
            "unknown_placeholders": reinsert_res.unknown_placeholders,
        },
        "llm_provider": f"{llm_res.provider}:{llm_res.model}",
        "latency_ms": latency_ms,
    }


@app.get("/api/audit")
def get_audit_logs(limit: int = Query(100, ge=1, le=500)) -> Dict[str, Any]:
    """Return audit records (without any raw PII)."""
    logs = audit_logger.get_logs(limit=limit)
    return {"count": len(logs), "logs": logs}


@app.get("/api/metrics")
def get_metrics(refresh_eval: bool = Query(False)) -> Dict[str, Any]:
    """Return live gateway telemetry and synthetic dataset evaluation metrics."""
    global _cached_eval_metrics
    live_stats = audit_logger.get_summary_stats()
    if _cached_eval_metrics is None or refresh_eval:
        _cached_eval_metrics = evaluate_synthetic_dataset(detector)
    return {
        "live_gateway": live_stats,
        "evaluation": _cached_eval_metrics,
    }


@app.get("/api/policies")
def get_policies() -> Dict[str, Any]:
    """Return all purpose-based privacy policies."""
    return {
        "purposes": PURPOSES,
        "entity_types": SUPPORTED_ENTITY_TYPES,
        "policies": policy_engine.get_all_policies(),
    }


@app.put("/api/policies/{purpose}")
def update_policy(purpose: str, req: PolicyUpdateRequest) -> Dict[str, Any]:
    """Update masking/blocking rules for a given processing purpose."""
    try:
        updated = policy_engine.update_policy(purpose, req.rules)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"purpose": purpose, "rules": updated}


@app.post("/api/policies/reset")
def reset_policies() -> Dict[str, Any]:
    """Reset all purpose policies to DPDP defaults."""
    return {"policies": policy_engine.reset_defaults()}
