"""Tests for local Indian PII detection (Presidio + spaCy + custom recognizers)."""

import pytest

from backend.detector import LocalPIIDetector


@pytest.fixture(scope="module")
def detector():
    return LocalPIIDetector()


def test_detect_indian_ids_and_contact(detector):
    text = (
        "Customer Aarav Sharma residing at Flat 402, Lotus Residency, Indiranagar, Bengaluru 560038. "
        "Aadhaar: 2345 6789 0123, PAN: ABCDE1234F, GSTIN: 29ABCDE1234F1Z5, "
        "Voter ID: ABC1234567, Passport: K1234567, "
        "Phone: +91-98765-43210, Email: aarav.sharma@example.in"
    )
    entities = detector.detect(text)
    found_types = {e.entity_type for e in entities}

    expected = {"AADHAAR", "PAN", "GSTIN", "VOTER_ID", "PASSPORT", "PHONE", "EMAIL", "ADDRESS"}
    assert expected.issubset(found_types), f"Missing types: {expected - found_types}"
    if detector.spacy_available:
        assert "PERSON" in found_types


def test_gstin_does_not_duplicate_embedded_pan(detector):
    text = "Business GSTIN: 29ABCDE1234F1Z5"
    entities = detector.detect(text)
    types = [e.entity_type for e in entities]
    assert "GSTIN" in types
    assert "PAN" not in types
