"""End-to-end security, policy blocking, leakage gate, Gemini error, and audit tests."""

import asyncio
import sqlite3
from unittest.mock import MagicMock

import httpx
import pytest

import backend.main as main_module
from backend.audit import AuditLogger
from backend.llm_service import LLMResponse, LLMServiceError, build_prompt
from backend.policies import PolicyEngine


class SyncASGIClient:
    """Synchronous wrapper over httpx.ASGITransport using SelectorEventLoop."""

    def __init__(self, app):
        self.app = app

    def post(self, url: str, json: dict):
        async def _req():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://test",
            ) as client:
                return await client.post(url, json=json)

        return asyncio.run(_req(), loop_factory=asyncio.SelectorEventLoop)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_audit.db"
    pol_file = tmp_path / "test_policies.json"
    test_audit = AuditLogger(db_path=str(db_file))
    test_policy = PolicyEngine(policy_file=str(pol_file))

    monkeypatch.setattr(main_module, "audit_logger", test_audit)
    monkeypatch.setattr(main_module, "policy_engine", test_policy)
    return SyncASGIClient(main_module.app), test_audit, db_file


def test_no_raw_pii_or_mapping_sent_to_gemini_and_audit_clean(client, monkeypatch):
    test_client, _, db_file = client

    captured = {}

    def fake_generate(sanitized_text, task, document_type):
        captured["sanitized_text"] = sanitized_text
        outbound = build_prompt(sanitized_text, task, document_type)
        captured["outbound"] = outbound
        return LLMResponse(
            text="Summary: Applicant <PERSON_1> with PAN <PAN_1> and Aadhaar <AADHAAR_1>.",
            provider="google-genai",
            model="gemini-2.5-flash",
            outbound_payload=outbound,
        )

    mock_llm = MagicMock()
    mock_llm.generate.side_effect = fake_generate
    monkeypatch.setattr(main_module, "llm_service", mock_llm)

    raw_doc = (
        "Applicant: Aarav Sharma, PAN: ABCDE1234F, "
        "Aadhaar: 2345 6789 0123, Phone: +91-98765-43210, Email: aarav.sharma@example.in"
    )
    resp = test_client.post(
        "/api/process",
        json={
            "text": raw_doc,
            "document_type": "Loan Application",
            "purpose": "Loan processing",
            "task": "Summarize",
            "masking_mode": "placeholder",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "SUCCESS"
    assert body["security_verification"]["passed"] is True
    assert body["security_verification"]["leakage_count"] == 0

    # Verify NO raw PII was ever sent to Gemini
    for secret in ["ABCDE1234F", "2345 6789 0123", "+91-98765-43210", "aarav.sharma@example.in"]:
        assert secret not in captured["sanitized_text"]
        assert secret not in captured["outbound"]

    # Verify local reinsertion restored values in final response
    assert "ABCDE1234F" in body["final_response"]
    assert "2345 6789 0123" in body["final_response"]

    # Verify SQLite audit log NEVER stores raw PII
    conn = sqlite3.connect(str(db_file))
    rows = conn.execute("SELECT sanitized_payload, blocked_reason FROM audit_logs").fetchall()
    conn.close()
    assert len(rows) == 1
    audit_blob = " ".join(str(x) for x in rows[0])
    for secret in ["ABCDE1234F", "2345 6789 0123", "+91-98765-43210", "aarav.sharma@example.in"]:
        assert secret not in audit_blob


def test_policy_blocks_aadhaar_for_marketing(client, monkeypatch):
    test_client, _, _ = client
    mock_llm = MagicMock()
    monkeypatch.setattr(main_module, "llm_service", mock_llm)

    resp = test_client.post(
        "/api/process",
        json={
            "text": "Send promo to Aarav Sharma, Aadhaar: 2345 6789 0123, Email: aarav@example.in",
            "document_type": "Other",
            "purpose": "Marketing",
            "task": "Summarize",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "BLOCKED_BY_POLICY"
    assert "AADHAAR" in body["blocked_entity_types"]
    mock_llm.generate.assert_not_called()


def test_leakage_gate_blocks_if_raw_pii_remains(client, monkeypatch):
    test_client, _, _ = client
    mock_llm = MagicMock()
    monkeypatch.setattr(main_module, "llm_service", mock_llm)

    # Simulate a masking failure that leaves raw PII in sanitized_text
    from backend.masker import MaskingResult

    def broken_mask(text, entities, mode="placeholder", entity_actions=None):
        return MaskingResult(sanitized_text=text, mapping={}, entity_counts={}, masked_entities=[])

    monkeypatch.setattr(main_module, "mask_entities", broken_mask)

    resp = test_client.post(
        "/api/process",
        json={
            "text": "Customer PAN: ABCDE1234F, Email: test@example.in",
            "document_type": "Loan Application",
            "purpose": "Loan processing",
            "task": "Summarize",
        },
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["status"] == "BLOCKED_LEAKAGE"
    assert body["security_verification"]["passed"] is False
    assert body["security_verification"]["leakage_count"] > 0
    mock_llm.generate.assert_not_called()


def test_gemini_unavailable_returns_clear_error(client, monkeypatch):
    test_client, _, _ = client

    mock_llm = MagicMock()
    mock_llm.generate.side_effect = LLMServiceError("Gemini API key is not configured.")
    monkeypatch.setattr(main_module, "llm_service", mock_llm)

    resp = test_client.post(
        "/api/process",
        json={
            "text": "Customer PAN: ABCDE1234F, Email: test@example.in",
            "document_type": "Loan Application",
            "purpose": "Loan processing",
            "task": "Summarize",
        },
    )
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "LLM_ERROR"
    assert "Gemini" in body["error"]
    assert body["security_verification"]["passed"] is True
