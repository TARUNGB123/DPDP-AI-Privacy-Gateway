"""Evaluation metrics for PII detection, leakage, reinsertion accuracy, and latency."""

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.detector import LocalPIIDetector, verify_no_pii_leakage
from backend.masker import mask_entities
from backend.recognizers import SUPPORTED_ENTITY_TYPES
from backend.reinserter import reinsert_placeholders


def _normalize_eval_text(entity_type: str, text: str) -> str:
    cleaned = text.strip()
    if entity_type in {"AADHAAR", "PHONE"}:
        return re.sub(r"[\s\-\+]+", "", cleaned)
    if entity_type in {"PAN", "GSTIN", "VOTER_ID", "PASSPORT"}:
        return re.sub(r"\s+", "", cleaned).upper()
    return re.sub(r"\s+", " ", cleaned).lower()


def evaluate_synthetic_dataset(
    detector: LocalPIIDetector,
    dataset_path: str = "data/synthetic_dataset.json",
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate local detection, masking leakage, reinsertion accuracy, and overhead latency
    against the labeled synthetic Indian dataset.
    """
    path = Path(dataset_path)
    if not path.exists():
        return {
            "dataset_found": False,
            "error": f"Synthetic dataset not found at {dataset_path}",
        }

    records: List[Dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    if max_samples is not None:
        records = records[:max_samples]

    tp_by_type: Dict[str, int] = {t: 0 for t in SUPPORTED_ENTITY_TYPES}
    fp_by_type: Dict[str, int] = {t: 0 for t in SUPPORTED_ENTITY_TYPES}
    fn_by_type: Dict[str, int] = {t: 0 for t in SUPPORTED_ENTITY_TYPES}

    total_leakage = 0
    reinsertion_scores: List[float] = []
    latencies_ms: List[float] = []

    for doc in records:
        text = doc["text"]
        gold_entities = doc.get("entities", [])

        t0 = time.perf_counter()
        predicted = detector.detect(text)
        mask_res = mask_entities(text, predicted, mode="placeholder")
        is_safe, leaked = verify_no_pii_leakage(
            mask_res.sanitized_text,
            predicted,
            mask_res.mapping,
            masking_mode="placeholder",
            detector=detector,
        )
        if not is_safe:
            total_leakage += len(leaked)

        # Simulate an LLM response that echoes all assigned placeholders
        if mask_res.mapping:
            simulated_llm_output = "Summary: " + ", ".join(mask_res.mapping.keys())
        else:
            simulated_llm_output = "Summary: No PII entities present."

        reinsert_res = reinsert_placeholders(simulated_llm_output, mask_res.mapping)
        reinsertion_scores.append(reinsert_res.reinsertion_accuracy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        # Match predicted vs gold by (entity_type, normalized_text) multiset
        gold_pool = [
            (g["entity_type"], _normalize_eval_text(g["entity_type"], g["text"]))
            for g in gold_entities
            if g["entity_type"] in SUPPORTED_ENTITY_TYPES
        ]
        pred_pool = [
            (p.entity_type, _normalize_eval_text(p.entity_type, p.text))
            for p in predicted
            if p.entity_type in SUPPORTED_ENTITY_TYPES
        ]

        matched_gold_indices = set()
        for p_type, p_val in pred_pool:
            found_idx = None
            for idx, (g_type, g_val) in enumerate(gold_pool):
                if idx in matched_gold_indices:
                    continue
                if p_type == g_type and (
                    p_val == g_val or p_val in g_val or g_val in p_val
                ):
                    found_idx = idx
                    break
            if found_idx is not None:
                matched_gold_indices.add(found_idx)
                tp_by_type[p_type] += 1
            else:
                fp_by_type[p_type] += 1

        for idx, (g_type, _) in enumerate(gold_pool):
            if idx not in matched_gold_indices:
                fn_by_type[g_type] += 1

    per_entity_metrics: Dict[str, Dict[str, Any]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for ent_type in SUPPORTED_ENTITY_TYPES:
        tp = tp_by_type[ent_type]
        fp = fp_by_type[ent_type]
        fn = fn_by_type[ent_type]
        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (
            (2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        per_entity_metrics[ent_type] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    overall_precision = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
    )
    overall_recall = (
        total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
    )
    avg_reinsertion = (
        sum(reinsertion_scores) / len(reinsertion_scores) if reinsertion_scores else 1.0
    )
    avg_latency = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    return {
        "dataset_found": True,
        "documents_evaluated": len(records),
        "overall_precision": round(overall_precision, 4),
        "overall_recall": round(overall_recall, 4),
        "pii_leakage_count": total_leakage,
        "reinsertion_accuracy": round(avg_reinsertion, 4),
        "avg_gateway_latency_ms": round(avg_latency, 2),
        "per_entity": per_entity_metrics,
    }
