"""Math answer verification and normalization for opsd_suite."""

from __future__ import annotations

import re
from typing import Optional


def normalize_answer(text: str) -> str:
    """Normalize a math answer string for comparison."""
    if not text:
        return ""
    text = text.strip()
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        text = boxed[-1]
    # Extract trailing number if present
    nums = re.findall(r"-?\d+\.?\d*", text)
    if nums:
        text = nums[-1]
    text = text.replace("$", "").replace("\\,", "").strip()
    text = re.sub(r"\s+", "", text)
    text = text.lower()
    return text


def verify_answer(prediction: str, reference: str) -> bool:
    """Check whether prediction matches reference answer."""
    pred_norm = normalize_answer(prediction)
    ref_norm = normalize_answer(reference)
    if not pred_norm or not ref_norm:
        return False
    if pred_norm == ref_norm:
        return True
    try:
        pred_val = float(pred_norm.replace(",", ""))
        ref_val = float(ref_norm.replace(",", ""))
        return abs(pred_val - ref_val) < 1e-6
    except ValueError:
        return False


def extract_final_answer(text: str) -> Optional[str]:
    """Extract final answer from model output."""
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        return boxed[-1].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return None
