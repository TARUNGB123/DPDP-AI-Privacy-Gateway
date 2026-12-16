"""Tests for consistent masking and format-preserving tokenization."""

from backend.masker import DetectedEntity, mask_entities


def test_repeated_entity_gets_same_placeholder():
    text = "Aarav Sharma submitted Aadhaar 2345 6789 0123. Aarav Sharma confirmed 2345-6789-0123."
    entities = [
        DetectedEntity("PERSON", "Aarav Sharma", text.index("Aarav Sharma"), text.index("Aarav Sharma") + 12, 0.9),
        DetectedEntity("AADHAAR", "2345 6789 0123", text.index("2345 6789 0123"), text.index("2345 6789 0123") + 14, 0.9),
        DetectedEntity("PERSON", "Aarav Sharma", text.rindex("Aarav Sharma"), text.rindex("Aarav Sharma") + 12, 0.9),
        DetectedEntity("AADHAAR", "2345-6789-0123", text.rindex("2345-6789-0123"), text.rindex("2345-6789-0123") + 14, 0.9),
    ]
    res = mask_entities(text, entities, mode="placeholder")

    assert res.sanitized_text.count("<PERSON_1>") == 2
    assert "<PERSON_2>" not in res.sanitized_text
    assert res.sanitized_text.count("<AADHAAR_1>") == 2
    assert res.mapping["<PERSON_1>"] == "Aarav Sharma"
    assert res.mapping["<AADHAAR_1>"] == "2345 6789 0123"


def test_multiple_people_distinct_placeholders():
    text = "Applicant Priya Nair and nominee Rohan Deshmukh."
    entities = [
        DetectedEntity("PERSON", "Priya Nair", text.index("Priya Nair"), text.index("Priya Nair") + 10, 0.9),
        DetectedEntity("PERSON", "Rohan Deshmukh", text.index("Rohan Deshmukh"), text.index("Rohan Deshmukh") + 14, 0.9),
    ]
    res = mask_entities(text, entities, mode="placeholder")
    assert "<PERSON_1>" in res.sanitized_text
    assert "<PERSON_2>" in res.sanitized_text
    assert res.mapping["<PERSON_1>"] == "Priya Nair"
    assert res.mapping["<PERSON_2>"] == "Rohan Deshmukh"


def test_format_preserving_tokenization():
    text = "PAN: ABCDE1234F, Aadhaar: 2345 6789 0123, Phone: +91-98765-43210"
    entities = [
        DetectedEntity("PAN", "ABCDE1234F", text.index("ABCDE1234F"), text.index("ABCDE1234F") + 10, 0.9),
        DetectedEntity("AADHAAR", "2345 6789 0123", text.index("2345 6789 0123"), text.index("2345 6789 0123") + 14, 0.9),
        DetectedEntity("PHONE", "+91-98765-43210", text.index("+91-98765-43210"), text.index("+91-98765-43210") + 15, 0.9),
    ]
    res = mask_entities(text, entities, mode="format_preserving")

    assert res.mode == "format_preserving"
    assert "ABCDE1234F" not in res.sanitized_text
    assert "2345 6789 0123" not in res.sanitized_text
    assert "+91-98765-43210" not in res.sanitized_text
    assert "<PAN_1>" not in res.sanitized_text
    assert len(res.mapping) == 3
    for token in res.mapping:
        assert token in res.sanitized_text
