"""Consistent PII masking and format-preserving tokenization."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class DetectedEntity:
    """Represents a single detected PII span in text."""

    entity_type: str
    text: str
    start: int
    end: int
    score: float
    source: str = "presidio"


@dataclass
class MaskingResult:
    """Result of masking or format-preserving tokenization."""

    sanitized_text: str
    mapping: Dict[str, str] = field(default_factory=dict)  # token -> original_text
    reverse_mapping: Dict[str, str] = field(default_factory=dict)  # norm_key -> token
    entity_counts: Dict[str, int] = field(default_factory=dict)
    masked_entities: List[Dict[str, object]] = field(default_factory=list)
    mode: str = "placeholder"  # "placeholder" or "format_preserving"


def _normalize_entity_key(entity_type: str, text: str) -> str:
    """Normalize entity text for consistent placeholder assignment within a request."""
    cleaned = text.strip()
    if entity_type in {"AADHAAR", "PHONE"}:
        return f"{entity_type}:{re.sub(r'[\s\-\+]+', '', cleaned)}"
    if entity_type in {"PAN", "GSTIN", "VOTER_ID", "PASSPORT"}:
        return f"{entity_type}:{re.sub(r'\s+', '', cleaned).upper()}"
    if entity_type in {"EMAIL", "PERSON", "ADDRESS"}:
        return f"{entity_type}:{re.sub(r'\s+', ' ', cleaned).lower()}"
    return f"{entity_type}:{cleaned}"


def _generate_format_preserving_token(entity_type: str, original: str, index: int) -> str:
    """Generate a format-preserving synthetic token that preserves structure/length."""
    idx_str = f"{index:04d}"
    if entity_type == "AADHAAR":
        # Preserve separators if present (e.g., 4-4-4)
        digits = f"9{index:03d}8{index:03d}7{index:03d}"[:12]
        if "-" in original:
            return f"{digits[0:4]}-{digits[4:8]}-{digits[8:12]}"
        if " " in original:
            return f"{digits[0:4]} {digits[4:8]} {digits[8:12]}"
        return digits
    if entity_type == "PAN":
        # Format: [A-Z]{5}[0-9]{4}[A-Z]
        return f"TOKPA{idx_str}Z"
    if entity_type == "GSTIN":
        # Format: 15 chars [0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]
        return f"99TOKGS{idx_str}Z1Z"
    if entity_type == "VOTER_ID":
        # Format: [A-Z]{3}[0-9]{7}
        return f"TOK{index:07d}"
    if entity_type == "PASSPORT":
        # Format: [A-Z][0-9]{7}
        return f"T{index:07d}"
    if entity_type == "PHONE":
        # Preserve +91 / space / hyphen style if present
        num = f"90000{index:05d}"[-10:]
        if original.strip().startswith("+91"):
            sep = "-" if "-" in original else (" " if " " in original[3:] else "")
            return f"+91{sep}{num[:5]}{sep}{num[5:]}" if sep else f"+91{num}"
        if "-" in original:
            return f"{num[:5]}-{num[5:]}"
        if " " in original.strip():
            return f"{num[:5]} {num[5:]}"
        return num
    if entity_type == "EMAIL":
        return f"user{index}@masked.invalid"
    if entity_type == "PERSON":
        return f"Person_{index:02d}"
    if entity_type == "ADDRESS":
        return f"Unit {index:02d}, Masked Street, City 000000"
    return f"TOK_{entity_type}_{index}"


def mask_entities(
    text: str,
    entities: List[DetectedEntity],
    mode: str = "placeholder",
    entity_actions: Optional[Dict[str, str]] = None,
) -> MaskingResult:
    """
    Replace detected PII entities in `text` with consistent typed placeholders
    or format-preserving tokens.

    Args:
        text: Original input text.
        entities: Non-overlapping detected entities (sorted or unsorted).
        mode: "placeholder" (e.g. <PERSON_1>) or "format_preserving".
        entity_actions: Optional mapping of entity_type -> action ("mask", "allow", "redact").
                        Entities with action "allow" are left unmasked.
    """
    if mode not in {"placeholder", "format_preserving"}:
        raise ValueError(f"Unsupported masking mode: {mode}")

    actions = entity_actions or {}
    sorted_entities = sorted(entities, key=lambda e: (e.start, -(e.end - e.start)))

    # Filter out overlaps just in case caller passed raw spans
    non_overlapping: List[DetectedEntity] = []
    last_end = -1
    for ent in sorted_entities:
        if ent.start >= last_end:
            non_overlapping.append(ent)
            last_end = ent.end

    mapping: Dict[str, str] = {}
    reverse_mapping: Dict[str, str] = {}
    type_counters: Dict[str, int] = {}
    masked_records: List[Dict[str, object]] = []

    output_parts: List[str] = []
    cursor = 0

    for ent in non_overlapping:
        action = actions.get(ent.entity_type, "mask")
        output_parts.append(text[cursor : ent.start])

        if action == "allow":
            output_parts.append(text[ent.start : ent.end])
            cursor = ent.end
            continue

        if action == "redact":
            token = f"[REDACTED_{ent.entity_type}]"
            output_parts.append(token)
            type_counters[ent.entity_type] = type_counters.get(ent.entity_type, 0) + 1
            masked_records.append(
                {
                    "entity_type": ent.entity_type,
                    "placeholder": token,
                    "action": "redact",
                    "start": ent.start,
                    "end": ent.end,
                }
            )
            cursor = ent.end
            continue

        # Default action: "mask"
        norm_key = _normalize_entity_key(ent.entity_type, ent.text)
        if norm_key in reverse_mapping:
            token = reverse_mapping[norm_key]
        else:
            next_idx = type_counters.get(ent.entity_type, 0) + 1
            type_counters[ent.entity_type] = next_idx
            if mode == "format_preserving":
                token = _generate_format_preserving_token(ent.entity_type, ent.text, next_idx)
            else:
                token = f"<{ent.entity_type}_{next_idx}>"
            reverse_mapping[norm_key] = token
            mapping[token] = ent.text

        output_parts.append(token)
        masked_records.append(
            {
                "entity_type": ent.entity_type,
                "placeholder": token,
                "action": "mask",
                "start": ent.start,
                "end": ent.end,
            }
        )
        cursor = ent.end

    output_parts.append(text[cursor:])
    sanitized_text = "".join(output_parts)

    return MaskingResult(
        sanitized_text=sanitized_text,
        mapping=mapping,
        reverse_mapping=reverse_mapping,
        entity_counts=type_counters,
        masked_entities=masked_records,
        mode=mode,
    )
