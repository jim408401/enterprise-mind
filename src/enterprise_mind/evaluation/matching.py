"""Decide whether a retrieved chunk contains an item's evidence.

Matching is by text rather than chunk id, so one test set works across chunking
strategies: evidence split across two chunks still counts if most of it is in one.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_STRIP = re.compile(r"[\s#*|`>_\-–—:：,，.。、;；!！?？()（）\[\]「」『』\"'“”‘’]+")

# share of the evidence that must appear contiguously in a chunk
MIN_COVERAGE = 0.6


def normalize(text: str) -> str:
    return _STRIP.sub("", text).lower()


def coverage(evidence: str, text: str) -> float:
    """Longest common contiguous run of `evidence` in `text`, as a share of the evidence (0-1)."""
    ev, tx = normalize(evidence), normalize(text)
    if not ev or not tx:
        return 0.0
    if ev in tx:
        return 1.0
    m = SequenceMatcher(None, ev, tx, autojunk=False).find_longest_match(0, len(ev), 0, len(tx))
    return m.size / len(ev)


def evidence_in_text(evidence: str, text: str, threshold: float = 0.85) -> bool:
    """Check generated evidence was copied from the source (tolerates punctuation/space differences)."""
    return coverage(evidence, text) >= threshold


def is_relevant(item, payload: dict, threshold: float = MIN_COVERAGE) -> bool:
    if not item.evidence:
        return False
    if item.document_id and payload.get("document_id") not in ("", None, item.document_id):
        return False
    return coverage(item.evidence, payload.get("text", "")) >= threshold
