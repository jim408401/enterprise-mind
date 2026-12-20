"""BM25-style sparse vectors (jieba tokenisation, works for CJK and Latin text).

Documents: term frequency through the BM25 saturation function (k1, b). Queries: weight 1
per term. Qdrant's sparse IDF modifier computes IDF server-side, so query · document equals
the BM25 score, and adding or removing documents needs no re-indexing.
"""

from __future__ import annotations

import logging
import re
import unicodedata
import zlib
from collections import Counter
from functools import lru_cache

from qdrant_client import models

_K1 = 1.2
_B = 0.75
_AVG_DOC_LEN = 256.0  # approximate token count of an 800-character chunk

# Stop words (text is converted to Simplified Chinese before tokenising)
STOPWORDS = frozenset(
    [
        "的",
        "了",
        "是",
        "在",
        "和",
        "与",
        "及",
        "或",
        "也",
        "就",
        "都",
        "而",
        "之",
        "其",
        "为",
        "为了",
        "对",
        "于",
        "以",
        "被",
        "把",
        "让",
        "从",
        "到",
        "由",
        "这",
        "那",
        "此",
        "该",
        "各",
        "个",
        "等",
        "吗",
        "呢",
        "吧",
        "啊",
        "呀",
        "请问",
        "请",
        "什么",
        "怎么",
        "如何",
        "哪些",
        "哪里",
        "是否",
        "可以",
        "能",
        "会",
        "要",
        "需要",
        "有",
        "没有",
        "一个",
        "我",
        "你",
        "他",
        "她",
        "我们",
        "你们",
        "们",
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "with",
        "as",
        "at",
        "from",
        "that",
        "this",
        "it",
        "what",
        "how",
        "which",
    ]
)

_TOKEN_OK = re.compile(r"[\w]", re.UNICODE)


@lru_cache(maxsize=1)
def _jieba():
    import jieba

    jieba.setLogLevel(logging.WARNING)
    jieba.initialize()
    return jieba


@lru_cache(maxsize=1)
def _t2s():
    from opencc import OpenCC

    return OpenCC("t2s")


def tokenize(text: str) -> list[str]:
    """Tokenise with jieba search mode (long words also split into shorter ones for recall),
    lower-case, and drop punctuation and stop words.

    jieba's dictionary is Simplified Chinese, so Traditional text is converted first;
    documents and queries go through the same conversion.
    """
    text = _t2s().convert(unicodedata.normalize("NFKC", text).lower())
    tokens = []
    for tok in _jieba().lcut_for_search(text):
        tok = tok.strip()
        if not tok or tok in STOPWORDS or not _TOKEN_OK.search(tok):
            continue
        tokens.append(tok)
    return tokens


def token_index(token: str) -> int:
    # stable hash (independent of PYTHONHASHSEED); collisions in 32 bits are negligible
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def _to_sparse(weights: dict[int, float]) -> models.SparseVector:
    items = sorted(weights.items())
    return models.SparseVector(indices=[i for i, _ in items], values=[v for _, v in items])


def document_sparse(text: str) -> models.SparseVector:
    tokens = tokenize(text)
    if not tokens:
        return models.SparseVector(indices=[], values=[])
    tf = Counter(tokens)
    norm = _K1 * (1 - _B + _B * len(tokens) / _AVG_DOC_LEN)
    weights: dict[int, float] = {}
    for tok, n in tf.items():
        idx = token_index(tok)
        weights[idx] = weights.get(idx, 0.0) + n * (_K1 + 1) / (n + norm)
    return _to_sparse(weights)


def query_sparse(text: str) -> models.SparseVector:
    return _to_sparse({token_index(t): 1.0 for t in set(tokenize(text))})
