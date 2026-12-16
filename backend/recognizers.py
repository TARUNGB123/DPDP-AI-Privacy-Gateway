"""Custom India-specific PII recognizers for Microsoft Presidio Analyzer and pure-Python fallback."""

from dataclasses import dataclass, field
from typing import Any, List, Tuple

try:
    from presidio_analyzer import Pattern, PatternRecognizer

    PRESIDIO_AVAILABLE = True
except (ImportError, OSError):
    Pattern = None  # type: ignore[assignment,misc]
    PatternRecognizer = None  # type: ignore[assignment,misc]
    PRESIDIO_AVAILABLE = False

SUPPORTED_ENTITY_TYPES: List[str] = [
    "PERSON",
    "ADDRESS",
    "AADHAAR",
    "PAN",
    "GSTIN",
    "VOTER_ID",
    "PASSPORT",
    "PHONE",
    "EMAIL",
]


@dataclass(frozen=True)
class RecognizerSpec:
    """Pure-Python specification for an Indian PII recognizer."""

    entity_type: str
    name: str
    patterns: List[Tuple[str, str, float]]  # (pattern_name, regex, score)
    context: List[str] = field(default_factory=list)


INDIAN_RECOGNIZER_SPECS: List[RecognizerSpec] = [
    RecognizerSpec(
        entity_type="AADHAAR",
        name="IndianAadhaarRecognizer",
        patterns=[
            (
                "aadhaar_spaced_or_hyphenated",
                r"\b[2-9][0-9]{3}[\s\-][0-9]{4}[\s\-][0-9]{4}\b",
                0.85,
            ),
            ("aadhaar_compact", r"\b[2-9][0-9]{11}\b", 0.65),
        ],
        context=["aadhaar", "aadhar", "uidai", "uid", "vid", "enrollment"],
    ),
    RecognizerSpec(
        entity_type="PAN",
        name="IndianPANRecognizer",
        patterns=[
            ("pan_standard", r"\b[A-Z]{3}[ABCFGHLJPTF][A-Z][0-9]{4}[A-Z]\b", 0.85),
            ("pan_general", r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", 0.65),
        ],
        context=["pan", "permanent account", "income tax", "tax id", "pan card"],
    ),
    RecognizerSpec(
        entity_type="GSTIN",
        name="IndianGSTINRecognizer",
        patterns=[
            ("gstin_standard", r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", 0.9),
        ],
        context=["gstin", "gst", "goods and services tax", "taxpayer", "gst no"],
    ),
    RecognizerSpec(
        entity_type="VOTER_ID",
        name="IndianVoterIDRecognizer",
        patterns=[
            ("voter_id_epic", r"\b[A-Z]{3}[0-9]{7}\b", 0.7),
        ],
        context=["voter", "voter id", "epic", "election", "electoral"],
    ),
    RecognizerSpec(
        entity_type="PASSPORT",
        name="IndianPassportRecognizer",
        patterns=[
            ("indian_passport", r"\b[A-PR-WYa-pr-wy][1-9][0-9]\s?[0-9]{4}[1-9]\b", 0.65),
            ("indian_passport_general", r"\b[A-Z][0-9]{7}\b", 0.55),
        ],
        context=["passport", "passport no", "passport number", "travel document"],
    ),
    RecognizerSpec(
        entity_type="PHONE",
        name="IndianPhoneRecognizer",
        patterns=[
            (
                "indian_mobile_country_code",
                r"(?:\+91[\s\-]?|91[\s\-]?)?[6-9][0-9]{4}[\s\-]?[0-9]{5}\b",
                0.85,
            ),
            ("indian_mobile_zero_prefix", r"\b0[6-9][0-9]{9}\b", 0.8),
        ],
        context=["phone", "mobile", "contact", "tel", "call", "whatsapp", "cell"],
    ),
    RecognizerSpec(
        entity_type="EMAIL",
        name="CustomEmailRecognizer",
        patterns=[
            (
                "email_standard",
                r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
                0.9,
            ),
        ],
        context=["email", "e-mail", "mail", "contact"],
    ),
    RecognizerSpec(
        entity_type="ADDRESS",
        name="IndianAddressRecognizer",
        patterns=[
            (
                "indian_full_address_with_pin",
                r"(?:Flat|House|Plot|Door|H\.?\s*No\.?|Shop|Suite|Block|Sector|Phase|"
                r"Floor|Bldg|Building|Apt|Apartment|No\.?)\s*[A-Za-z0-9\-\/#]+(?:,\s*[A-Za-z0-9\s\.\-\/]+){1,6}"
                r"(?:,\s*|\s*-\s*|\s+)[1-9][0-9]{5}\b",
                0.85,
            ),
            (
                "indian_street_address_with_pin",
                r"\b[0-9]{1,4}[A-Za-z]?(?:/[0-9A-Za-z]+)?,\s*[A-Za-z0-9\s\.\-]+?"
                r"(?:Road|Rd|Street|St|Marg|Nagar|Colony|Layout|Vihar|Enclave|Puram|Extension|Ext|Chowk|Lane|Cross|Main)"
                r"(?:,\s*[A-Za-z\s\.\-]+){0,4}(?:,\s*|\s*-\s*|\s+)[1-9][0-9]{5}\b",
                0.85,
            ),
            (
                "indian_pin_city_address",
                r"\b[A-Za-z][A-Za-z\s\.]{2,35},\s*[A-Za-z][A-Za-z\s]{2,25}(?:\s*-\s*|\s+)[1-9][0-9]{5}\b",
                0.72,
            ),
        ],
        context=[
            "address",
            "residing at",
            "resident of",
            "located at",
            "pin",
            "pincode",
            "postal",
        ],
    ),
]


def get_indian_recognizers() -> List[Any]:
    """Return custom India-specific Presidio PatternRecognizers when Presidio is available."""
    if not PRESIDIO_AVAILABLE:
        return []

    recognizers = []
    for spec in INDIAN_RECOGNIZER_SPECS:
        patterns = [
            Pattern(name=p_name, regex=p_regex, score=p_score)
            for p_name, p_regex, p_score in spec.patterns
        ]
        recognizers.append(
            PatternRecognizer(
                supported_entity=spec.entity_type,
                name=spec.name,
                patterns=patterns,
                context=spec.context,
                supported_language="en",
            )
        )
    return recognizers
