"""Display labels shared by the backend reports and the web UI (English and Traditional Chinese)."""

from __future__ import annotations

LANGUAGES = ("en", "zh-TW")

MODE_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "dense": "Dense (vector)",
        "bm25": "BM25 (keyword)",
        "hybrid": "Hybrid (RRF)",
        "hybrid_rerank": "Hybrid + rerank",
    },
    "zh-TW": {
        "dense": "Dense（向量）",
        "bm25": "BM25（關鍵字）",
        "hybrid": "混合檢索（RRF）",
        "hybrid_rerank": "混合檢索＋Rerank",
    },
}

STRATEGY_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "structure": "By document structure",
        "recursive": "Recursive character split",
        "fixed": "Fixed size + overlap",
    },
    "zh-TW": {
        "structure": "依文件結構切分",
        "recursive": "遞迴字元切分",
        "fixed": "固定長度＋重疊",
    },
}

METRIC_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "faithfulness": "Faithfulness (answer grounded in the sources)",
        "answer_relevancy": "Answer relevancy",
        "context_precision": "Context precision (relevant passages ranked first)",
        "context_recall": "Context recall (sources cover the reference answer)",
    },
    "zh-TW": {
        "faithfulness": "Faithfulness（回答忠於檢索內容，越高越少幻覺）",
        "answer_relevancy": "Answer Relevancy（回答切題程度）",
        "context_precision": "Context Precision（相關內容是否排在前面）",
        "context_recall": "Context Recall（標準答案需要的資訊是否都被檢索到）",
    },
}


def norm_lang(lang: str | None) -> str:
    return "zh-TW" if lang and lang.lower().startswith("zh") else "en"


def mode_label(mode: str, lang: str = "en") -> str:
    return MODE_LABELS[norm_lang(lang)].get(mode, mode)


def strategy_label(strategy: str, lang: str = "en") -> str:
    return STRATEGY_LABELS[norm_lang(lang)].get(strategy, strategy)


def metric_label(metric: str, lang: str = "en") -> str:
    return METRIC_LABELS[norm_lang(lang)].get(metric, metric)
