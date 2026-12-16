"""Local placeholder reinsertion with missing/unknown placeholder reporting."""

import re
from dataclasses import dataclass, field
from typing import Dict, List


PLACEHOLDER_PATTERN = re.compile(r"<[A-Z_]+_\d+>")


@dataclass
class ReinsertionResult:
    """Result of restoring placeholders in an LLM response."""

    restored_text: str
    restored_placeholders: List[str] = field(default_factory=list)
    missing_placeholders: List[str] = field(default_factory=list)
    unknown_placeholders: List[str] = field(default_factory=list)
    reinsertion_accuracy: float = 1.0


def reinsert_placeholders(
    llm_response: str,
    mapping: Dict[str, str],
) -> ReinsertionResult:
    """
    Restore exact, valid placeholders in `llm_response` using the local `mapping`.

    - Only replaces exact keys present in `mapping`.
    - Never confuses two different entities' values.
    - Reports placeholders from `mapping` that were dropped by the LLM.
    - Reports any unknown placeholder-like tokens invented by the LLM without
      altering or inventing values for them.
    """
    if not llm_response:
        missing = list(mapping.keys())
        accuracy = 1.0 if not mapping else 0.0
        return ReinsertionResult(
            restored_text=llm_response,
            restored_placeholders=[],
            missing_placeholders=missing,
            unknown_placeholders=[],
            reinsertion_accuracy=accuracy,
        )

    if not mapping:
        unknown = sorted(set(PLACEHOLDER_PATTERN.findall(llm_response)))
        return ReinsertionResult(
            restored_text=llm_response,
            restored_placeholders=[],
            missing_placeholders=[],
            unknown_placeholders=unknown,
            reinsertion_accuracy=1.0,
        )

    # Sort keys longest-first and build a single-pass regex so replacement values
    # containing placeholder-like strings can never be double-replaced.
    sorted_keys = sorted(mapping.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in sorted_keys))

    restored_set = set()

    def _replace(match: re.Match) -> str:
        token = match.group(0)
        restored_set.add(token)
        return mapping[token]

    restored_text = pattern.sub(_replace, llm_response)

    restored_placeholders = [k for k in mapping if k in restored_set]
    missing_placeholders = [k for k in mapping if k not in restored_set]

    # Detect any placeholder-shaped tokens still remaining in restored_text
    unknown_placeholders = sorted(
        {tok for tok in PLACEHOLDER_PATTERN.findall(restored_text) if tok not in mapping}
    )

    accuracy = len(restored_placeholders) / len(mapping) if mapping else 1.0

    return ReinsertionResult(
        restored_text=restored_text,
        restored_placeholders=restored_placeholders,
        missing_placeholders=missing_placeholders,
        unknown_placeholders=unknown_placeholders,
        reinsertion_accuracy=round(accuracy, 4),
    )
