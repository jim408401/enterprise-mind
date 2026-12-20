"""BM25 風格的稀疏向量（jieba 中文斷詞）。

文件端：詞頻經 BM25 飽和函數（k1、b）計算權重；查詢端：每個詞權重 1。
IDF 由 Qdrant 的 sparse 向量 IDF modifier 在伺服器端計算，
因此「查詢稀疏向量 · 文件稀疏向量」就等於 BM25 分數，且新增／刪除文件不需重建索引。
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
_AVG_DOC_LEN = 256.0  # 以 800 字 chunk 斷詞後的大約詞數

# 常見無意義詞（斷詞前已轉簡體，這裡只需簡體＋英文）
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
    """jieba 搜尋模式斷詞（長詞再切短詞，提升召回），轉小寫、去標點與停用詞。

    jieba 詞典以簡體為主，先把繁體轉成簡體斷詞效果好很多；
    文件與查詢走同一套轉換，比對結果不受影響。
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
    # 穩定雜湊（不受 PYTHONHASHSEED 影響），32 位元空間碰撞機率可忽略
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
