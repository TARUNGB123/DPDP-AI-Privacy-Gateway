"""SQLite audit logging for the DPDP Privacy Gateway.

IMPORTANT: Never stores raw original documents or PII mappings in SQLite.
Only sanitized outbound payloads, entity type metadata, and security telemetry are logged.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class AuditLogger:
    """Thread-safe SQLite audit logger."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        resolved = db_path or os.getenv("AUDIT_DB_PATH", "data/audit_logs.db")
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    timestamp TEXT NOT NULL,
                    document_type TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    task TEXT NOT NULL,
                    masking_mode TEXT NOT NULL,
                    entity_types TEXT NOT NULL,
                    entities_detected INTEGER NOT NULL DEFAULT 0,
                    entities_masked INTEGER NOT NULL DEFAULT 0,
                    leakage_count INTEGER NOT NULL DEFAULT 0,
                    reinsertion_accuracy REAL NOT NULL DEFAULT 1.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    blocked_reason TEXT,
                    llm_provider TEXT NOT NULL,
                    sanitized_payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_event(
        self,
        *,
        request_id: str,
        document_type: str,
        purpose: str,
        task: str,
        masking_mode: str,
        entity_types: List[str],
        entities_detected: int,
        entities_masked: int,
        leakage_count: int,
        reinsertion_accuracy: float,
        latency_ms: float,
        status: str,
        llm_provider: str,
        sanitized_payload: str,
        blocked_reason: Optional[str] = None,
    ) -> None:
        """Persist an audit record without any raw PII."""
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    request_id, timestamp, document_type, purpose, task, masking_mode,
                    entity_types, entities_detected, entities_masked, leakage_count,
                    reinsertion_accuracy, latency_ms, status, blocked_reason,
                    llm_provider, sanitized_payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    timestamp,
                    document_type,
                    purpose,
                    task,
                    masking_mode,
                    json.dumps(sorted(set(entity_types))),
                    entities_detected,
                    entities_masked,
                    leakage_count,
                    reinsertion_accuracy,
                    round(latency_ms, 2),
                    status,
                    blocked_reason,
                    llm_provider,
                    sanitized_payload,
                ),
            )
            conn.commit()

    def get_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return recent audit logs ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT request_id, timestamp, document_type, purpose, task, masking_mode,
                       entity_types, entities_detected, entities_masked, leakage_count,
                       reinsertion_accuracy, latency_ms, status, blocked_reason,
                       llm_provider, sanitized_payload
                FROM audit_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["entity_types"] = json.loads(item["entity_types"])
            except (json.JSONDecodeError, TypeError):
                item["entity_types"] = []
            results.append(item)
        return results

    def get_summary_stats(self) -> Dict[str, Any]:
        """Compute aggregate gateway telemetry from audit logs."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(entities_detected), 0) AS total_entities_detected,
                    COALESCE(SUM(entities_masked), 0) AS total_entities_masked,
                    COALESCE(SUM(CASE WHEN status LIKE 'BLOCKED%' THEN 1 ELSE 0 END), 0) AS blocked_requests,
                    COALESCE(SUM(leakage_count), 0) AS total_leakage_count,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(reinsertion_accuracy), 1.0) AS avg_reinsertion_accuracy
                FROM audit_logs
                """
            ).fetchone()

        return {
            "total_requests": int(row["total_requests"]),
            "total_entities_detected": int(row["total_entities_detected"]),
            "total_entities_masked": int(row["total_entities_masked"]),
            "blocked_requests": int(row["blocked_requests"]),
            "total_leakage_count": int(row["total_leakage_count"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
            "avg_reinsertion_accuracy": round(float(row["avg_reinsertion_accuracy"]), 4),
        }
