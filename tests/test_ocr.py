import pytest

from enterprise_mind.config import Settings
from enterprise_mind.ollama import OllamaClient, OllamaError
from enterprise_mind.parsing.ocr import FallbackOcr, OcrUnavailable, VlmOcr, build_ocr_engine

from .fixtures import text_image


class Broken:
    def ocr(self, image):
        raise OllamaError("down")

    def describe(self, image):
        raise OllamaError("down")


class Works:
    def ocr(self, image):
        return "備案結果"

    def describe(self, image):
        return ""


def test_fallback_uses_next_engine():
    assert FallbackOcr([Broken(), Works()]).ocr(text_image()) == "備案結果"


def test_fallback_raises_when_all_fail():
    with pytest.raises(OcrUnavailable):
        FallbackOcr([Broken()]).ocr(text_image())


def test_describe_failure_is_soft():
    assert FallbackOcr([Broken()]).describe(text_image()) == ""


def test_build_engine_on_linux_is_vlm_only():
    s = Settings(ocr_engine="auto")
    engine = build_ocr_engine(s, OllamaClient(s))
    assert [type(e) for e in engine.engines][0] is VlmOcr


def test_ollama_client_payloads():
    import httpx

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        seen[request.url.path] = body
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": " # 標題 "}})
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]] * len(body["input"])})

    s = Settings(embed_batch_size=2)
    client = OllamaClient(s, transport=httpx.MockTransport(handler))
    assert client.chat_with_image("p", text_image()) == "# 標題"
    chat = seen["/api/chat"]
    assert chat["model"] == "gemma4:e4b" and chat["messages"][0]["images"]
    assert len(client.embed(["a", "b", "c"])) == 3
    assert seen["/api/embed"]["model"] == "bge-m3"


def test_ollama_client_error():
    import httpx

    s = Settings()
    client = OllamaClient(
        s, transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    )
    with pytest.raises(OllamaError):
        client.embed(["a"])
