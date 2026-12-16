"""Purpose-based DPDP privacy policy engine."""

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.masker import DetectedEntity
from backend.recognizers import SUPPORTED_ENTITY_TYPES

PURPOSES: List[str] = [
    "Loan processing",
    "KYC verification",
    "Customer support",
    "Insurance claims",
    "Marketing",
]

VALID_ACTIONS = {"mask", "redact", "block", "allow"}

DEFAULT_POLICIES: Dict[str, Dict[str, str]] = {
    "Loan processing": {
        "PERSON": "mask",
        "ADDRESS": "mask",
        "AADHAAR": "mask",
        "PAN": "mask",
        "GSTIN": "mask",
        "VOTER_ID": "mask",
        "PASSPORT": "mask",
        "PHONE": "mask",
        "EMAIL": "mask",
    },
    "KYC verification": {
        "PERSON": "mask",
        "ADDRESS": "mask",
        "AADHAAR": "mask",
        "PAN": "mask",
        "GSTIN": "mask",
        "VOTER_ID": "mask",
        "PASSPORT": "mask",
        "PHONE": "mask",
        "EMAIL": "mask",
    },
    "Customer support": {
        "PERSON": "mask",
        "ADDRESS": "redact",
        "AADHAAR": "block",
        "PAN": "redact",
        "GSTIN": "mask",
        "VOTER_ID": "block",
        "PASSPORT": "block",
        "PHONE": "mask",
        "EMAIL": "mask",
    },
    "Insurance claims": {
        "PERSON": "mask",
        "ADDRESS": "mask",
        "AADHAAR": "mask",
        "PAN": "mask",
        "GSTIN": "mask",
        "VOTER_ID": "redact",
        "PASSPORT": "mask",
        "PHONE": "mask",
        "EMAIL": "mask",
    },
    "Marketing": {
        "PERSON": "mask",
        "ADDRESS": "redact",
        "AADHAAR": "block",
        "PAN": "block",
        "GSTIN": "block",
        "VOTER_ID": "block",
        "PASSPORT": "block",
        "PHONE": "mask",
        "EMAIL": "mask",
    },
}


class PolicyEngine:
    """Manages purpose-based masking and blocking rules."""

    def __init__(self, policy_file: Optional[str] = None) -> None:
        default_path = os.getenv("POLICY_FILE_PATH", "data/policies.json")
        self.policy_path = Path(policy_file or default_path)
        self._policies: Dict[str, Dict[str, str]] = deepcopy(DEFAULT_POLICIES)
        self._load()

    def _load(self) -> None:
        if self.policy_path.exists():
            try:
                data = json.loads(self.policy_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for purpose, rules in data.items():
                        if purpose in self._policies and isinstance(rules, dict):
                            for ent, act in rules.items():
                                if ent in SUPPORTED_ENTITY_TYPES and act in VALID_ACTIONS:
                                    self._policies[purpose][ent] = act
            except (json.JSONDecodeError, OSError):
                self._policies = deepcopy(DEFAULT_POLICIES)

    def _save(self) -> None:
        self.policy_path.parent.mkdir(parents=True, exist_ok=True)
        self.policy_path.write_text(
            json.dumps(self._policies, indent=2), encoding="utf-8"
        )

    def get_all_policies(self) -> Dict[str, Dict[str, str]]:
        return deepcopy(self._policies)

    def get_policy(self, purpose: str) -> Dict[str, str]:
        if purpose not in self._policies:
            raise ValueError(
                f"Unknown purpose '{purpose}'. Valid purposes: {', '.join(PURPOSES)}"
            )
        return deepcopy(self._policies[purpose])

    def update_policy(self, purpose: str, rules: Dict[str, str]) -> Dict[str, str]:
        if purpose not in self._policies:
            raise ValueError(
                f"Unknown purpose '{purpose}'. Valid purposes: {', '.join(PURPOSES)}"
            )
        for ent, action in rules.items():
            if ent not in SUPPORTED_ENTITY_TYPES:
                raise ValueError(f"Unsupported entity type: {ent}")
            if action not in VALID_ACTIONS:
                raise ValueError(
                    f"Invalid action '{action}' for {ent}. Must be one of {sorted(VALID_ACTIONS)}"
                )
        self._policies[purpose].update(rules)
        self._save()
        return deepcopy(self._policies[purpose])

    def reset_defaults(self) -> Dict[str, Dict[str, str]]:
        self._policies = deepcopy(DEFAULT_POLICIES)
        self._save()
        return deepcopy(self._policies)

    def evaluate(
        self, purpose: str, entities: List[DetectedEntity]
    ) -> Tuple[bool, List[str], Dict[str, str]]:
        """
        Evaluate detected entities against the policy for `purpose`.

        Returns:
            (is_blocked, blocked_entity_types, entity_actions_map)
        """
        rules = self.get_policy(purpose)
        detected_types = {e.entity_type for e in entities}
        blocked_types = sorted(
            ent for ent in detected_types if rules.get(ent, "mask") == "block"
        )
        return (len(blocked_types) > 0, blocked_types, rules)
