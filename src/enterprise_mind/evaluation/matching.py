"""判斷檢索到的 chunk 是否包含標準答案的原文出處（evidence）。

用文字比對而不是 chunk id，這樣不同切塊策略切出來的 chunk 也能用同一份評測集比較：
evidence 被切成兩半時，只要大部分落在同一塊就算命中。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_STRIP = re.compile(r"[\s#*|`>_\-–—:：,，.。、;；!！?？()（）\[\]「」『』\"'“”‘’]+")

# evidence 至少有這個比例連續出現在 chunk 裡才算命中
MIN_COVERAGE = 0.6


def normalize(text: str) -> str:
    return _STRIP.sub("", text).lower()


def coverage(evidence: str, text: str) -> float:
    """evidence 在 text 中最長連續相同片段佔 evidence 的比例（0~1）。"""
    ev, tx = normalize(evidence), normalize(text)
    if not ev or not tx:
        return 0.0
    if ev in tx:
        return 1.0
    m = SequenceMatcher(None, ev, tx, autojunk=False).find_longest_match(0, len(ev), 0, len(tx))
    return m.size / len(ev)


def evidence_in_text(evidence: str, text: str, threshold: float = 0.85) -> bool:
    """出題時驗證 evidence 真的是從原文複製的（容許少量標點或空白差異）。"""
    return coverage(evidence, text) >= threshold


def is_relevant(item, payload: dict, threshold: float = MIN_COVERAGE) -> bool:
    if not item.evidence:
        return False
    if item.document_id and payload.get("document_id") not in ("", None, item.document_id):
        return False
    return coverage(item.evidence, payload.get("text", "")) >= threshold
