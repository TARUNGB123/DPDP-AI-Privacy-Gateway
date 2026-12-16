"""Tests for local placeholder reinsertion."""

from backend.reinserter import reinsert_placeholders


def test_correct_reinsertion_multiple_people():
    mapping = {
        "<PERSON_1>": "Priya Nair",
        "<PERSON_2>": "Rohan Deshmukh",
        "<PAN_1>": "ABCDE1234F",
    }
    llm_output = "Loan approved for <PERSON_1> (PAN: <PAN_1>) with co-applicant <PERSON_2>."
    res = reinsert_placeholders(llm_output, mapping)

    assert res.restored_text == "Loan approved for Priya Nair (PAN: ABCDE1234F) with co-applicant Rohan Deshmukh."
    assert res.reinsertion_accuracy == 1.0
    assert res.missing_placeholders == []
    assert res.unknown_placeholders == []


def test_missing_and_unknown_placeholders_handled_safely():
    mapping = {
        "<PERSON_1>": "Aarav Sharma",
        "<AADHAAR_1>": "2345 6789 0123",
    }
    # LLM dropped <AADHAAR_1> and hallucinated <PAN_9>
    llm_output = "Summary for <PERSON_1>. Reference ID <PAN_9> noted."
    res = reinsert_placeholders(llm_output, mapping)

    assert "Aarav Sharma" in res.restored_text
    assert "<PAN_9>" in res.restored_text
    assert res.missing_placeholders == ["<AADHAAR_1>"]
    assert res.unknown_placeholders == ["<PAN_9>"]
    assert res.reinsertion_accuracy == 0.5
