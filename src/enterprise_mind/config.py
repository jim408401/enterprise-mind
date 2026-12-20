"""集中管理設定。所有值都可用 `EM_` 開頭的環境變數或 `.env` 覆寫。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EM_", env_file=".env", extra="ignore")

    # --- 路徑 ---
    data_dir: Path = Path("data")

    # --- Ollama（LLM / VLM / Embedding）---
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout: float = 300.0
    vlm_model: str = "gemma4:e4b"
    embed_model: str = "bge-m3"
    embed_batch_size: int = 16

    # --- 問答（LLM）---
    llm_model: str = "gemma4:e4b"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192  # 上下文長度；24GB Mac 跑 e4b 用 8K 很寬裕
    # 是否啟用模型的思考模式；None＝不傳此參數，交給模型預設
    llm_think: bool | None = None

    # --- 檢索與 Rerank ---
    retrieval_prefetch: int = 40  # dense 與 BM25 各自取回的候選數
    retrieval_candidates: int = 30  # RRF 融合後送進 Rerank 的數量
    context_top_k: int = 6  # Rerank 後放進提示詞的 chunk 數
    rerank_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "auto"  # auto：Apple Silicon 用 mps，否則 cpu
    reranker_max_length: int = 512
    # Rerank 分數（0~1）低於此值的 chunk 視為不相關；全部不相關就回答「找不到」
    relevance_threshold: float = 0.02
    history_turns: int = 6  # 多輪對話帶入的歷史訊息數（user＋assistant 各算一則）

    # --- 評測（RAGAS 評審模型；預設沿用問答的 LLM）---
    eval_judge_model: str | None = None
    # 評審模型的結構化輸出方式；Ollama 支援 json_schema，不穩時可改 json 或 md_json
    eval_judge_mode: Literal["json_schema", "json", "md_json"] = "json_schema"

    # --- Qdrant ---
    # 預設連 Docker 服務；設成 ":memory:" 可在測試或臨時環境使用記憶體模式。
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "enterprise_mind_chunks"
    embed_dim: int = 1024  # bge-m3 dense 向量維度

    # --- 解析與 OCR ---
    # vlm：只用 Ollama VLM；ocrmac：只用 macOS Vision；auto：先 VLM，失敗改用 ocrmac
    ocr_engine: Literal["vlm", "ocrmac", "auto"] = "auto"
    # PDF 頁面文字層字數低於此值，視為掃描頁，改走 OCR
    scanned_page_min_chars: int = 20
    ocr_render_scale: float = 2.0
    ocr_max_image_side: int = 1600
    # 文字型文件中的圖片／圖表是否交給 VLM 產生描述
    describe_pictures: bool = True
    picture_min_side: int = 160  # 小於此尺寸（px）的圖片（logo、icon）略過
    # Docling 模型目錄；離線環境請先下載模型並指到這裡
    docling_artifacts_path: Path | None = None

    # --- 切塊 ---
    # structure：依章節／表格結構切分（預設）；recursive：遞迴字元切分；fixed：固定長度
    chunk_strategy: Literal["structure", "recursive", "fixed"] = "structure"
    chunk_size: int = 800  # 字元數（中文約等於字數）
    chunk_overlap: int = 120
    table_rows_per_chunk: int = 30

    # --- 上傳 ---
    max_upload_mb: int = 200
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".xlsx", ".png", ".jpg", ".jpeg"]
    )

    # --- 背景任務 ---
    # 測試時設 true，任務會在呼叫端同步執行
    huey_immediate: bool = False

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "enterprise_mind.db"

    @property
    def huey_db_path(self) -> Path:
        return self.data_dir / "huey.db"

    @property
    def parsed_dir(self) -> Path:
        """解析結果快取：評測比較切塊策略時不必重新解析與 OCR。"""
        return self.data_dir / "parsed"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
