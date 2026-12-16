"""Local PII detection engine using Microsoft Presidio Analyzer, spaCy NER, and Indian recognizers."""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.masker import DetectedEntity
from backend.recognizers import (
    INDIAN_RECOGNIZER_SPECS,
    PRESIDIO_AVAILABLE,
    SUPPORTED_ENTITY_TYPES,
    get_indian_recognizers,
)

try:
    import spacy
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    SPACY_IMPORT_OK = True
    SPACY_IMPORT_ERROR = ""
except (ImportError, OSError) as exc:
    spacy = None  # type: ignore[assignment]
    AnalyzerEngine = None  # type: ignore[assignment,misc]
    RecognizerRegistry = None  # type: ignore[assignment,misc]
    NlpEngineProvider = None  # type: ignore[assignment,misc]
    SPACY_IMPORT_OK = False
    SPACY_IMPORT_ERROR = str(exc)

logger = logging.getLogger(__name__)

# Common non-person words that NER or heuristics occasionally misclassify as PERSON
_PERSON_FALSE_POSITIVES = {
    "aadhaar",
    "aadhar",
    "pan",
    "gstin",
    "voter",
    "voter id",
    "passport",
    "epic",
    "kyc",
    "uidai",
    "loan",
    "insurance",
    "support",
    "marketing",
    "email",
    "phone",
    "mobile",
    "address",
    "pincode",
    "india",
    "indian",
    "rupees",
    "inr",
    "applicant",
    "customer",
    "nominee",
    "policyholder",
    "residing",
    "bengaluru",
    "mumbai",
    "delhi",
    "hyderabad",
    "chennai",
    "kolkata",
    "pune",
    "jaipur",
    "kochi",
    "lucknow",
    "gurugram",
}

# Context-cued person name pattern used ONLY when spaCy NER is unavailable
_FALLBACK_PERSON_PATTERN = re.compile(
    r"(?:Applicant Name|Co-Applicant|Applicant|Customer|Nominee|Policyholder|"
    r"Primary contact|Name|relationship manager|for|to|Mr\.|Mrs\.|Ms\.|Dr\.)"
    r"[: \t]+([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){1,2})\b"
)


class LocalPIIDetector:
    """100% local PII detector powered by Presidio Analyzer + spaCy NER + custom Indian recognizers."""

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        self.spacy_model = spacy_model
        self.spacy_available = False
        self.model_status_message = ""
        self.analyzer = self._build_analyzer()

    def _build_analyzer(self) -> Optional[Any]:
        if not (PRESIDIO_AVAILABLE and SPACY_IMPORT_OK):
            self.spacy_available = False
            self.model_status_message = (
                f"Presidio/spaCy native extension unavailable ({SPACY_IMPORT_ERROR}). "
                "Running pure-Python Indian PII recognizers and local NER fallback."
            )
            logger.warning(self.model_status_message)
            return None

        registry = RecognizerRegistry()
        registry.load_predefined_recognizers()
        for recognizer in get_indian_recognizers():
            registry.add_recognizer(recognizer)

        try:
            spacy.load(self.spacy_model)
            nlp_config = {
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": self.spacy_model}],
            }
            provider = NlpEngineProvider(nlp_configuration=nlp_config)
            nlp_engine = provider.create_engine()
            self.spacy_available = True
            self.model_status_message = f"Loaded spaCy model '{self.spacy_model}' locally."
            return AnalyzerEngine(
                nlp_engine=nlp_engine,
                registry=registry,
                supported_languages=["en"],
            )
        except OSError as exc:
            self.spacy_available = False
            self.model_status_message = (
                f"spaCy model '{self.spacy_model}' is not installed. "
                f"Install it with: python -m spacy download {self.spacy_model}. "
                "Running pure-Python Indian PII recognizers in fallback mode."
            )
            logger.warning(self.model_status_message, exc_info=exc)
            return None

    def detect(self, text: str, score_threshold: float = 0.45) -> List[DetectedEntity]:
        """Detect all supported Indian & general PII entities locally."""
        if not text or not text.strip():
            return []

        raw_entities: List[DetectedEntity] = []

        if self.analyzer is not None:
            results = self.analyzer.analyze(
                text=text,
                entities=SUPPORTED_ENTITY_TYPES,
                language="en",
                score_threshold=score_threshold,
            )
            for res in results:
                span_text = text[res.start : res.end]
                if res.entity_type == "PERSON" and self._is_person_false_positive(span_text):
                    continue
                raw_entities.append(
                    DetectedEntity(
                        entity_type=res.entity_type,
                        text=span_text,
                        start=res.start,
                        end=res.end,
                        score=round(float(res.score), 3),
                        source="spacy+presidio" if res.entity_type == "PERSON" else "presidio",
                    )
                )
        else:
            # Pure-Python fallback using the exact same Indian recognizer specs
            for spec in INDIAN_RECOGNIZER_SPECS:
                for _, regex, score in spec.patterns:
                    if score < score_threshold:
                        continue
                    for match in re.finditer(regex, text):
                        raw_entities.append(
                            DetectedEntity(
                                entity_type=spec.entity_type,
                                text=match.group(0),
                                start=match.start(),
                                end=match.end(),
                                score=round(float(score), 3),
                                source="regex_fallback",
                            )
                        )

            # Fallback local PERSON heuristic
            for match in _FALLBACK_PERSON_PATTERN.finditer(text):
                person_name = match.group(1)
                if not self._is_person_false_positive(person_name):
                    raw_entities.append(
                        DetectedEntity(
                            entity_type="PERSON",
                            text=person_name,
                            start=match.start(1),
                            end=match.end(1),
                            score=0.7,
                            source="local_person_fallback",
                        )
                    )

        return self._resolve_overlaps(raw_entities)

    @staticmethod
    def _is_person_false_positive(span_text: str) -> bool:
        cleaned = span_text.strip().lower()
        if len(cleaned) < 2:
            return True
        if cleaned in _PERSON_FALSE_POSITIVES:
            return True
        if any(ch.isdigit() for ch in cleaned):
            return True
        return False

    @staticmethod
    def _resolve_overlaps(entities: List[DetectedEntity]) -> List[DetectedEntity]:
        """
        Resolve overlapping entity spans by preferring:
        1. Higher confidence score
        2. Longer span length (e.g., GSTIN over embedded PAN)
        3. Earlier start offset
        """
        if not entities:
            return []

        ranked = sorted(
            entities,
            key=lambda e: (-e.score, -(e.end - e.start), e.start),
        )
        selected: List[DetectedEntity] = []

        for candidate in ranked:
            overlaps = any(
                not (candidate.end <= kept.start or candidate.start >= kept.end)
                for kept in selected
            )
            if not overlaps:
                selected.append(candidate)

        return sorted(selected, key=lambda e: e.start)


def verify_no_pii_leakage(
    sanitized_text: str,
    detected_entities: List[DetectedEntity],
    mapping: Dict[str, str],
    entity_actions: Optional[Dict[str, str]] = None,
    masking_mode: str = "placeholder",
    detector: Optional[LocalPIIDetector] = None,
) -> Tuple[bool, List[str]]:
    """
    Verify that no raw detected PII remains in the outbound sanitized text.

    Returns:
        (is_safe, list_of_leaked_values)
    """
    actions = entity_actions or {}
    leaked: List[str] = []

    for ent in detected_entities:
        if actions.get(ent.entity_type, "mask") == "allow":
            continue
        val = ent.text.strip()
        if not val:
            continue
        if val in sanitized_text:
            leaked.append(f"{ent.entity_type}:{val}")

    for orig_val in mapping.values():
        val = orig_val.strip()
        if val and val in sanitized_text:
            leaked.append(f"MAPPED:{val}")

    if detector is not None and masking_mode == "placeholder":
        scrubbed = re.sub(r"<[A-Z_]+_\d+>", " ", sanitized_text)
        scrubbed = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", scrubbed)
        residual = detector.detect(scrubbed, score_threshold=0.75)
        for ent in residual:
            if actions.get(ent.entity_type, "mask") == "allow":
                continue
            leaked.append(f"RESIDUAL_{ent.entity_type}:{ent.text}")

    unique_leaked = sorted(set(leaked))
    return (len(unique_leaked) == 0, unique_leaked)
