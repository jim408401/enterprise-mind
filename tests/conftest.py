"""測試設定：不需 Ollama、Qdrant、Docker。

- Qdrant 用記憶體模式
- Ollama 換成假客戶端（固定向量、固定 OCR 輸出）
- Huey 立即模式，上傳後同步完成入庫
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="em-test-"))
os.environ.update(
    {
        "EM_DATA_DIR": str(_TMP / "data"),
        "EM_QDRANT_URL": ":memory:",
        "EM_HUEY_IMMEDIATE": "true",
        "EM_EMBED_DIM": "64",
        "EM_OCR_ENGINE": "vlm",
    }
)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from enterprise_mind.config import get_settings  # noqa: E402
from enterprise_mind.db import Base, get_engine  # noqa: E402
from enterprise_mind.services import Services, set_services  # noqa: E402
from enterprise_mind.vectorstore import VectorStore  # noqa: E402

FAKE_OCR_MARKDOWN = """# 掃描公告

## 一、加班規定

加班需事先經主管核准，每月上限 46 小時。

| 項目 | 費率 |
| --- | --- |
| 平日加班 | 1.34 倍 |
| 假日加班 | 1.67 倍 |

[Figure] 長條圖顯示 2025 年各月加班時數，12 月最高。
"""


def fake_vector(text: str, dim: int = 64) -> list[float]:
    """以字元 bigram 雜湊產生的穩定向量，相近文字會有相近向量。"""
    v = [0.0] * dim
    t = text.replace(" ", "")
    for i in range(len(t) - 1):
        h = int(hashlib.md5(t[i : i + 2].encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class FakeOllama:
    def __init__(self, dim: int = 64):
        self.dim = dim
        self.embed_calls = 0
        self.fail_embed = False

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        from enterprise_mind.ollama import OllamaError

        if self.fail_embed:
            raise OllamaError("模擬 Ollama 無法連線")
        self.embed_calls += 1
        return [fake_vector(t, self.dim) for t in texts]

    def chat_with_image(self, prompt: str, image: Image.Image, model: str | None = None) -> str:
        return FAKE_OCR_MARKDOWN

    # --- 問答 ---
    # 測試可設定 chat_reply（改寫問題）與 answer_reply（最終回答）；
    # 預設回答會引用 [1]，並把收到的訊息記在 last_messages 供檢查
    chat_reply: str | None = None
    answer_reply: str = "根據規定，病假超過三天需附醫院診斷證明 [1]。"
    last_messages: list[dict] | None = None
    chat_prompts: list[str] = []

    def chat(self, messages: list[dict], model: str | None = None) -> str:
        self.chat_prompts = [*self.chat_prompts, messages[-1]["content"]]
        return self.chat_reply if self.chat_reply is not None else messages[-1]["content"]

    def chat_stream(self, messages: list[dict], model: str | None = None):
        self.last_messages = messages
        text = self.answer_reply
        for i in range(0, len(text), 4):
            yield text[i : i + 4]

    def chat_json(self, messages: list[dict], schema=None, model: str | None = None) -> dict:
        """Test-set generation: use the first full sentence of the excerpt as evidence."""
        import re

        content = messages[-1]["content"]
        if "certainly cannot answer" in content:
            return {"questions": ["公司的股票代號是多少？", "員工餐廳明天的菜單是什麼？"]}
        m = re.search(r'Excerpt:\n"""\n(.*?)\n"""', content, re.S)
        text = m.group(1) if m else ""
        sents = [x.strip() for x in re.split(r"(?<=[。！？])|\n", text) if len(x.strip()) >= 12]
        if not sents:
            return {"question": "", "answer": "", "evidence": ""}
        ev = sents[0].lstrip("#").strip()
        return {"question": f"請問{ev[:14]}的相關規定為何？", "answer": ev, "evidence": ev}

    def list_models(self) -> list[dict]:
        return [
            {
                "name": "gemma4:e4b",
                "size": 9_600_000_000,
                "family": "gemma4",
                "parameter_size": "8B",
                "quantization": "Q4_K_M",
                "capabilities": ["completion", "vision"],
            },
            {
                "name": "bge-m3:latest",
                "size": 1_200_000_000,
                "family": "bert",
                "parameter_size": "567M",
                "quantization": "F16",
                "capabilities": ["embedding"],
            },
        ]

    def ping(self) -> list[str]:
        return ["gemma4:e4b", "bge-m3:latest"]


class FakeOcr:
    def __init__(self):
        self.ocr_calls = 0
        self.describe_calls = 0

    def ocr(self, image: Image.Image) -> str:
        self.ocr_calls += 1
        return FAKE_OCR_MARKDOWN

    def describe(self, image: Image.Image) -> str:
        self.describe_calls += 1
        return "這是一張流程圖：申請 → 主管核准 → 人資備查。"


class FakeReranker:
    """以字元 bigram 重疊率當相關分數（0~1）。"""

    def __init__(self):
        self.calls = 0

    def score(self, query: str, passages):
        self.calls += 1

        def grams(t):
            t = "".join(t.split())
            return {t[i : i + 2] for i in range(len(t) - 1)}

        q = grams(query)
        return [len(q & grams(p)) / (len(q) or 1) for p in passages]


@pytest.fixture
def settings():
    return get_settings()


@pytest.fixture
def services(settings):
    engine = get_engine(settings.db_path)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    svc = Services(
        settings=settings,
        ollama=FakeOllama(),
        ocr=FakeOcr(),
        vectors=VectorStore(settings),
        reranker=FakeReranker(),
    )
    set_services(svc)
    yield svc
    set_services(None)


@pytest.fixture
def client(services):
    from enterprise_mind.api.main import app

    with TestClient(app) as c:
        yield c
