# enterprise-mind

An offline, self-hosted knowledge base with retrieval-augmented generation (RAG). Upload PDFs, Word and Excel files or images, then ask questions in natural language and get answers that cite the file, page and section they came from. Everything runs on your own machine with [Ollama](https://ollama.com): no cloud APIs, and no data leaves the device.

Runs on macOS, Windows and Linux.

## Features

- **Document ingestion**: multi-file upload with background processing, live progress and duplicate detection (SHA-256).
- **Layout-aware parsing**: Docling for PDF and Word (headings, tables, page numbers), openpyxl for Excel, OCR for scanned pages and images, and optional figure descriptions from a vision model.
- **Configurable chunking**: by document structure (default), recursive character splitting, or fixed size with overlap.
- **Hybrid retrieval**: dense vectors plus BM25 keyword search, fused with Reciprocal Rank Fusion, then reranked with a cross-encoder.
- **Grounded answers**: every claim cites its source, the model says so when the documents do not contain the answer, follow-up questions are rewritten using the conversation, and answers come back in the language of the question.
- **Knowledge bases**: keep documents in separate collections and search one, several or all of them.
- **Evaluation**: generate a test set from your documents, then measure retrieval (Hit@k, MRR), compare chunking strategies, and score answers with RAGAS, using a local judge model.
- **Settings page**: switch between installed Ollama models, download new ones, and tune chunking, reranking, retrieval and OCR without editing files or restarting.
- **Web UI in English and Traditional Chinese**: follows the browser language by default.

## Architecture

```
Upload (FastAPI)
  └─ dedupe (SHA-256) → store file → SQLite record
       └─ background queue (Huey + SQLite)
            ├─ parse: PDF / Word → Docling · Excel → openpyxl · images and scanned pages → OCR
            │         figures → vision model description (optional)
            ├─ chunk: structure | recursive | fixed
            ├─ embed: Ollama embedding model
            ├─ BM25 sparse vector: jieba tokeniser (CJK and Latin text)
            └─ write to Qdrant (dense + sparse named vectors)

Question (/chat, /chat/stream)
  ├─ rewrite follow-ups into standalone questions
  ├─ hybrid search: dense + BM25 → RRF fusion
  ├─ rerank with a cross-encoder, drop passages below the relevance threshold
  │    └─ nothing relevant → "not found", the LLM is not called
  └─ the LLM answers from the numbered passages and cites them as [n]
```

| Component | Default |
| --- | --- |
| Chat and vision model | Ollama `gemma4:e4b` (any installed model can be selected) |
| Embedding model | Ollama `bge-m3` |
| Reranker | `BAAI/bge-reranker-v2-m3` via sentence-transformers (CUDA, Apple MPS or CPU) |
| Vector store | Qdrant: embedded in a local folder, or a Qdrant server |
| OCR | the vision model, with Apple Vision (macOS) or RapidOCR (all platforms) as the built-in engine |
| Backend | FastAPI, Huey, SQLAlchemy + SQLite |
| Web UI | Streamlit |
| Evaluation | RAGAS with the judge running on Ollama's OpenAI-compatible endpoint |

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/download)
- Optional: Docker, to run Qdrant as a separate server
- Memory: 16 GB or more is comfortable with the default models. Smaller machines can pick smaller models on the Settings page.

## Installation

### 1. Install uv and Ollama

macOS:

```bash
brew install uv
brew install --cask ollama        # or download the app from ollama.com
```

Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -fsSL https://ollama.com/install.sh | sh
```

Windows (PowerShell):

```powershell
winget install astral-sh.uv
winget install Ollama.Ollama
```

### 2. Get the code and install dependencies

```bash
git clone https://github.com/jim408401/enterprise-mind.git
cd enterprise-mind
uv sync
cp .env.example .env              # Windows: copy .env.example .env
```

`uv sync` creates a virtual environment in `.venv`; `uv run` uses it automatically, so there is nothing to activate.

On Linux, the default PyTorch wheel includes CUDA support. On a machine without an NVIDIA GPU you can install the smaller CPU build first:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. Download models

```bash
ollama pull gemma4:e4b
ollama pull bge-m3
uv run enterprise-mind download-models     # reranker, Docling layout and table models
```

After this step the app works fully offline. You can also skip the `ollama pull` commands and download models from the Settings page, or start with `uv run enterprise-mind start --pull`.

### 4. Start

```bash
uv run enterprise-mind
```

This one command starts Ollama if it is not running, then the API, the background worker and the web UI, and opens http://127.0.0.1:8501 in your browser. Press Ctrl+C to stop everything.

To use it, create a knowledge base on the **Upload** page, add a few documents, and ask questions on the **Chat** page.

## Choosing models

Open **Settings → Models**. The lists show the models installed in Ollama, filtered by what they can do:

| Role | Needs | Examples |
| --- | --- | --- |
| Chat model | text generation | `gemma4:e4b`, `qwen3:8b`, `llama3.1:8b` |
| Vision model | image input | `gemma4:e4b`, `qwen2.5vl:7b`, `llava:7b` |
| Embedding model | embeddings | `bge-m3`, `nomic-embed-text`, `mxbai-embed-large` |

To add a model, type its name from the [Ollama library](https://ollama.com/library) under **Download a model**.

Each embedding model gets its own Qdrant collection, so switching models never mixes vectors. After switching the embedding model or the chunking settings, the app shows how many documents use the old index and offers **Re-index now**.

## Configuration

Settings are layered:

1. Defaults in `src/enterprise_mind/config.py`
2. Environment variables with the `EM_` prefix, or `.env`
3. Changes saved on the Settings page, stored in `data/settings.json`

| Option | Default | Notes |
| --- | --- | --- |
| `EM_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama address |
| `EM_LLM_MODEL` / `EM_VLM_MODEL` / `EM_EMBED_MODEL` | `gemma4:e4b` / `gemma4:e4b` / `bge-m3` | also on the Settings page |
| `EM_QDRANT_URL` | `local` | `local` (embedded) or a server URL such as `http://localhost:6333` |
| `EM_OCR_ENGINE` | `auto` | `auto`, `vlm`, `rapidocr`, `ocrmac` (macOS only) |
| `EM_DESCRIBE_PICTURES` | `true` | describe figures with the vision model |
| `EM_CHUNK_STRATEGY` | `structure` | `structure`, `recursive`, `fixed` |
| `EM_CHUNK_SIZE` / `EM_CHUNK_OVERLAP` | `800` / `120` | characters |
| `EM_RERANK_ENABLED` | `true` | turn the cross-encoder off on slow machines |
| `EM_RERANKER_DEVICE` | `auto` | `auto`, `cuda`, `mps`, `cpu` |
| `EM_RELEVANCE_THRESHOLD` | `0.02` | rerank score below which a passage is dropped |
| `EM_CONTEXT_TOP_K` | `6` | passages sent to the LLM |
| `EM_UI_LANGUAGE` | `auto` | `auto`, `en`, `zh-TW` |
| `EM_DATA_DIR` | `data` | uploads, database, parse cache, settings |

### Qdrant server (optional)

The default embedded mode stores vectors in `data/qdrant-local` and needs no extra software. To run Qdrant as a server instead:

```bash
docker compose up -d
```

and set `EM_QDRANT_URL=http://localhost:6333` in `.env`. `uv run enterprise-mind` starts the container automatically when Docker is available.

## Evaluation

Install the optional dependencies once:

```bash
uv sync --extra eval
```

Then open the **Evaluation** page:

1. **Test sets**: generate questions from a knowledge base. Each question comes with a reference answer and the exact source sentence. A few questions the documents cannot answer are added to check that the system admits it. You can edit questions in the table or add chat answers you rated.
2. **Run**: choose any of
   - **Retrieval test**: Hit@1/3/5/10 and MRR@10 for dense, BM25, hybrid and hybrid + rerank. No LLM calls.
   - **Chunking comparison**: builds a temporary index per chunking strategy and compares them on the same questions.
   - **Answer test**: answer rate, refusal accuracy, citation rate, and RAGAS Faithfulness, Answer Relevancy, Context Precision and Context Recall.
3. **Reports**: tables and charts, downloadable as Markdown in English or Chinese.

From the command line:

```bash
uv run enterprise-mind eval generate --kb HR --name hr -n 20 --negative 3
uv run enterprise-mind eval run --name hr --chunking
```

| Metric | Meaning |
| --- | --- |
| Hit@k | share of questions whose source passage is in the top k results |
| MRR@10 | mean reciprocal rank of the source passage |
| Answer rate | answerable questions the system did not wrongly decline |
| Refusal accuracy | unanswerable questions the system correctly declined |
| Citation rate | answers that cite at least one source |
| Faithfulness | how well the answer is supported by the retrieved passages |

Generated questions come from a single passage, so they are easier than real questions. Add questions your users actually ask for a more realistic score.

## Commands

| Command | Purpose |
| --- | --- |
| `uv run enterprise-mind` | start everything (same as `start`) |
| `uv run enterprise-mind start --pull` | also download missing Ollama models |
| `uv run enterprise-mind check` | check Ollama, models and Qdrant |
| `uv run enterprise-mind download-models` | download the reranker and Docling models |
| `uv run enterprise-mind api` / `ui` / `worker` | run one component on its own |
| `uv run enterprise-mind eval generate` / `eval run` | evaluation from the command line |

## API

Interactive documentation is at http://127.0.0.1:8000/docs while the app runs.

```bash
# create a knowledge base
curl -X POST localhost:8000/knowledge-bases -H 'Content-Type: application/json' \
     -d '{"name": "HR", "created_by": "alice"}'

# upload files (PDF / DOCX / XLSX / PNG / JPG)
curl -X POST localhost:8000/knowledge-bases/<kb_id>/documents \
     -F files=@handbook.pdf -F files=@leave-policy.docx -F uploaded_by=alice

# processing status: queued → parsing → ocr / describing → embedding → ready | failed
curl localhost:8000/knowledge-bases/<kb_id>/documents

# ask (pass conversation_id back for follow-up questions)
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
     -d '{"question": "How many days of sick leave do we get?", "kb_ids": ["<kb_id>"]}'

# streaming answer (NDJSON: meta → query → sources → token… → done)
curl -N -X POST localhost:8000/chat/stream -H 'Content-Type: application/json' \
     -d '{"question": "What does a sick note need to include?"}'
```

| Endpoint | Purpose |
| --- | --- |
| `POST/GET/DELETE /knowledge-bases` | manage knowledge bases |
| `POST /knowledge-bases/{id}/documents` | upload files |
| `GET /documents/{id}/chunks` | inspect chunks |
| `POST /documents/{id}/reindex`, `POST /knowledge-bases/{id}/reindex` | re-process |
| `POST /chat`, `POST /chat/stream`, `POST /search` | ask, stream, retrieve only |
| `GET/DELETE /conversations/{id}`, `PUT /messages/{id}/feedback` | history and feedback |
| `GET/PUT/DELETE /settings`, `POST /reindex-stale` | runtime settings |
| `GET /models`, `POST /models/pull` | installed Ollama models, downloads |
| `/eval/testsets`, `/eval/runs` | evaluation |
| `GET /health` | service status |

### Duplicate handling

| Upload | Result |
| --- | --- |
| Same content already in the knowledge base | skipped |
| Same file name, new content | replaces the old version (old vectors are removed) |
| Same content as a failed document | processed again |

### Stored chunk metadata

Each chunk in Qdrant carries `kb_id`, `document_id`, `filename`, `page_start`, `page_end`, `section`, `sheet`, `kinds` (text, table, figure…), `ocr`, `headings`, `chunk_index`, `content_hash`, `uploaded_by` and the chunk text.

## Development

```bash
uv sync --extra eval
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Tests need neither Ollama nor Qdrant: they use an in-memory Qdrant and fake model clients.

## Project layout

```
src/enterprise_mind/
  api/            FastAPI app: documents, chat, evaluation, system (settings, models, health)
  evaluation/     test sets, retrieval and answer metrics, chunking comparison, RAGAS, reports
  parsing/        PDF, Word, Excel, image parsers and OCR engines
  ui/             Streamlit app, pages and translations
  chunking.py     chunking strategies
  config.py       settings (defaults, .env, data/settings.json)
  ingest.py       parse → chunk → embed → store
  launcher.py     one-command start for macOS, Windows and Linux
  rag.py          hybrid retrieval, reranking and cited answers
  reranker.py     cross-encoder reranker
  sparse.py       BM25 sparse vectors
  vectorstore.py  Qdrant access
  worker.py       embedded background worker
tests/
```
