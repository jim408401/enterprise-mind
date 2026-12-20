# enterprise-mind

完全離線、跑在 Mac 上的企業內部知識問答平台（Advanced RAG）。使用者自行上傳文件，系統在背景解析、切塊、向量化後存入知識庫。

> 已完成：**里程碑 1** 文件入庫管線、**里程碑 2** 混合檢索＋Rerank＋引用回答、**里程碑 3** Streamlit 前端、**里程碑 4** 評測（自動出題、檢索／Chunking／RAGAS 評測）。

## 架構

```
上傳（FastAPI，多檔）
  └─ SHA-256 去重 → 存檔 → SQLite 記錄（status: queued）
       └─ Huey 背景佇列（SQLite，免額外服務）
            ├─ 解析 parsing
            │   ├─ PDF：逐頁檢查文字層
            │   │    ├─ 文字頁 → Docling（版面、標題層級、表格結構）
            │   │    └─ 掃描頁 → VLM OCR（Ollama gemma4:e4b）→ Markdown
            │   ├─ Word → Docling（失敗改用 python-docx）
            │   ├─ Excel → openpyxl（每張工作表一頁，表格分段且重複表頭）
            │   ├─ 圖片 → VLM OCR
            │   └─ 文件中的圖片／圖表 → VLM 產生描述文字一併入庫
            ├─ OCR 備案：macOS Vision（ocrmac）
            ├─ 切塊（預設依結構：不跨章節、不跨工作表；另有遞迴切分、固定長度可切換）
            │    └─ 解析結果快取在 data/parsed，換切塊策略或評測時不必重新 OCR
            ├─ embedding（Ollama bge-m3，1024 維）
            ├─ BM25 稀疏向量（jieba 斷詞，繁體先轉簡體再斷詞）
            └─ 寫入 Qdrant（status: ready）

問答（/chat、/chat/stream）
  ├─ 多輪對話：用 LLM 把追問改寫成獨立問題
  ├─ 混合檢索：dense（bge-m3）＋ BM25（Qdrant sparse＋IDF）各取 40 筆，RRF 融合取 30 筆
  ├─ Rerank：bge-reranker-v2-m3（MPS）重新排序，低於門檻的丟掉，取前 6 筆
  │    └─ 全部不相關 → 直接回答「找不到」，不呼叫 LLM
  └─ gemma4:e4b 依參考資料回答，句尾標 [n] 引用；資料不足就說找不到

評測（前端「評測」頁或 enterprise-mind eval）
  ├─ 自動出題：LLM 讀 chunk 出題，附標準答案與「逐字原文出處」，並驗證出處真的在原文中
  ├─ 檢索評測：Hit@1/3/5/10、MRR@10，比較 Dense／BM25／混合／混合＋Rerank
  ├─ Chunking 比較：三種策略各建暫存 collection，用同一份評測集比較
  └─ 回答評測：作答率、拒答正確率、引用率＋RAGAS（評審同樣用本機 Ollama）
```

| 元件 | 選用 |
| --- | --- |
| LLM / VLM | Ollama＋`gemma4:e4b`（問答與 OCR 共用一個模型） |
| Embedding | Ollama＋`bge-m3` |
| Reranker | `BAAI/bge-reranker-v2-m3`（sentence-transformers CrossEncoder，Apple Silicon 用 MPS＋fp16） |
| 向量庫 | Qdrant（Docker），單一 collection、以 `kb_id` 過濾；dense＋sparse 具名向量 |
| 關鍵字檢索 | BM25：jieba 斷詞＋OpenCC 繁轉簡，存成 Qdrant sparse 向量，IDF 由 Qdrant 計算 |
| 前端 | Streamlit（知識問答、上傳文件、文件管理、評測） |
| 評測 | RAGAS（Faithfulness、Answer Relevancy、Context Precision／Recall），評審模型走 Ollama 的 OpenAI 相容端點 |
| 文件解析 | Docling、python-docx、openpyxl、pypdfium2；備案 OCR `ocrmac` |
| 後端 | FastAPI、Huey＋SQLite、SQLAlchemy |
| 開發 | uv、pytest、ruff |

## 本機啟動（Mac，24GB RAM）

### 1. 安裝工具與模型

```bash
brew install uv ollama
ollama pull gemma4:e4b   # 也可以略過，啟動時會詢問是否下載
ollama pull bge-m3
```

### 2. 安裝專案

> ⚠️ 不要把專案放在 `~/Desktop` 或 `~/Documents`。如果有開 iCloud「桌面與文件」同步，iCloud 會把 `.venv` 裡的檔案標成隱藏，導致 `ModuleNotFoundError: No module named 'enterprise_mind'`；SQLite 資料庫放在同步資料夾也容易損壞。建議放在 `~/Projects` 之類不同步的位置。

```bash
git clone https://github.com/jim408401/enterprise-mind.git
cd enterprise-mind
uv sync              # 自動建立 .venv 虛擬環境並安裝所有套件
cp .env.example .env
```

不需要手動建立或啟用虛擬環境：`uv sync` 會在專案內建立 `.venv`，之後所有指令都用 `uv run` 執行，會自動使用這個環境。

### 3. 下載 Reranker 與 Docling 模型（一次即可，之後完全離線）

```bash
uv run enterprise-mind download-models
```

會下載 `bge-reranker-v2-m3`（約 2.2GB，存在 Hugging Face 快取）和 Docling 的版面與表格模型（存到 `data/docling-models`）。`.env` 裡的 `EM_DOCLING_ARTIFACTS_PATH=data/docling-models` 會讓 Docling 只讀本機模型。下載完成後可在 shell 設定 `export HF_HUB_OFFLINE=1`，確保不再連網。

### 4. 啟動

```bash
uv run enterprise-mind
```

這一行會依序：

1. 檢查 Qdrant，沒在跑就自動 `docker compose up -d`（請先開 Docker Desktop）
2. 檢查 Ollama，沒在跑就自動開啟 Ollama App；缺模型會詢問是否下載（加 `--pull` 直接下載）
3. 同時啟動 API、背景 worker、前端，並自動開啟瀏覽器 <http://127.0.0.1:8501>

所有服務的訊息都會顯示在同一個終端機，按 Ctrl+C 一次全部關閉。Qdrant 容器會繼續在背景執行，要關閉請用 `docker compose down`。

> 為什麼是三個服務？API 負責回應網頁操作；worker 專門在背景處理耗時的解析與 OCR，上傳大檔時網頁才不會卡住；前端是另一個 Streamlit 程式。`enterprise-mind` 會幫你一起管理它們。

<details>
<summary>個別啟動（除錯用）</summary>

```bash
uv run enterprise-mind check    # 檢查 Ollama 模型與 Qdrant
uv run enterprise-mind api      # 後端 API：http://127.0.0.1:8000/docs
uv run enterprise-mind worker   # 背景入庫；24GB 建議維持 1 個 worker
uv run enterprise-mind ui       # 前端：http://127.0.0.1:8501
```

</details>

前端有三頁：

- **知識問答**：用標籤選擇查詢範圍（不選＝全部知識庫）；沒有對話時會依文件提供建議問題；回答即時串流，引用以藍色編號標示，下方可展開來源（檔名、頁碼、章節、相關度）；每則回答可按讚／倒讚（存進資料庫，之後可當評測資料）；側欄的對話紀錄依日期分組，可刪除
- **上傳文件**：在對話框新增知識庫、拖曳多檔上傳，處理進度每 3 秒自動更新
- **文件管理**：統計卡片、依狀態篩選，點表格中的一列就能檢視切塊、重新處理或刪除（刪除前會確認）；有文件處理中時會自動更新

介面會跟著系統的淺色／深色模式。使用者名稱和系統狀態在側欄底部的「設定」。

第一次提問時會載入 Reranker（約 10 秒），之後就很快。

## API 使用範例

完整互動式文件：<http://127.0.0.1:8000/docs>

```bash
# 建立知識庫
curl -X POST localhost:8000/knowledge-bases \
  -H 'content-type: application/json' \
  -d '{"name": "人資", "description": "人事規章", "created_by": "jim"}'

# 多檔上傳（PDF / Word / Excel / PNG / JPG）
curl -X POST localhost:8000/knowledge-bases/<kb_id>/documents \
  -F files=@員工手冊.pdf -F files=@請假規定.docx -F uploaded_by=jim

# 查詢狀態：queued → parsing → ocr → embedding → ready / failed
curl localhost:8000/knowledge-bases/<kb_id>/documents
curl localhost:8000/documents/<doc_id>

# 檢視切塊結果、重新索引、刪除
curl localhost:8000/documents/<doc_id>/chunks
curl -X POST localhost:8000/documents/<doc_id>/reindex
curl -X DELETE localhost:8000/documents/<doc_id>

# 問答（回傳 conversation_id，帶回去就能多輪對話）
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "病假要附什麼證明？", "kb_ids": ["<kb_id>"], "user": "jim"}'

# 串流問答（NDJSON：meta → query → sources → token… → done）
curl -N -X POST localhost:8000/chat/stream -H 'content-type: application/json' \
  -d '{"question": "那超過三天呢？", "conversation_id": "<conversation_id>"}'

# 只做檢索（混合檢索＋Rerank），除錯與評測用
curl -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "病假要附什麼證明", "kb_ids": ["<kb_id>"]}'
```

| 端點 | 說明 |
| --- | --- |
| `POST /knowledge-bases` | 建立知識庫（名稱不可重複） |
| `GET /knowledge-bases` | 列出知識庫（含文件數） |
| `DELETE /knowledge-bases/{id}` | 刪除知識庫及其所有文件、檔案、向量 |
| `POST /knowledge-bases/{id}/documents` | 多檔上傳，回傳每個檔案的處理結果 |
| `GET /knowledge-bases/{id}/documents?status=` | 列出文件，可依狀態篩選 |
| `GET /documents/{id}` | 文件狀態、頁數、chunk 數、OCR 頁數、錯誤訊息 |
| `GET /documents/{id}/chunks` | 檢視切塊與 metadata |
| `POST /documents/{id}/reindex` | 重新解析並索引 |
| `DELETE /documents/{id}` | 刪除文件、檔案與向量 |
| `POST /knowledge-bases/{id}/reindex` | 整個知識庫重新索引 |
| `POST /chat` | 問答，回傳答案、引用編號、來源 |
| `POST /chat/stream` | 串流問答（NDJSON） |
| `POST /search` | 只做檢索＋Rerank |
| `GET /conversations` / `GET /conversations/{id}` / `DELETE` | 對話紀錄 |
| `GET /health` | Ollama 模型與 Qdrant 狀態 |

### 上傳去重規則

| 情況 | 結果 |
| --- | --- |
| 同知識庫已有相同內容（hash 相同） | `duplicate`，略過不處理 |
| 相同內容但上次處理失敗 | `requeued`，重新排入佇列 |
| 同檔名、內容不同 | `updated`，視為新版本，舊向量與舊檔清除後重新索引 |
| 新文件 | `created` |
| 不支援的格式、空檔、超過大小上限 | `rejected` |

不同知識庫之間允許放同一份文件。

## 每個 chunk 存的 metadata

Qdrant payload：`text`、`document_id`、`kb_id`、`filename`、`page_start`、`page_end`、`section`（例如 `人事規章 > 第一章 請假 > 1.1 病假`）、`headings`、`sheet`（Excel）、`kinds`（text / table / figure…）、`ocr`、`uploaded_by`、`content_hash`、`chunk_index`。

送進 embedding 的文字會在前面加上「文件：檔名／章節：路徑」，讓向量帶有上下文；`text` 欄位存原文，回答時引用用。

## 設定

所有設定都可用 `EM_` 開頭的環境變數或 `.env` 覆寫，完整清單見 [`src/enterprise_mind/config.py`](src/enterprise_mind/config.py)。常用的：

| 變數 | 預設 | 說明 |
| --- | --- | --- |
| `EM_VLM_MODEL` | `gemma4:e4b` | OCR 與圖表描述用的視覺模型 |
| `EM_EMBED_MODEL` | `bge-m3` | Embedding 模型 |
| `EM_QDRANT_URL` | `http://localhost:6333` | 設為 `:memory:` 可不用 Docker（資料不保留） |
| `EM_OCR_ENGINE` | `auto` | `auto`＝先 VLM 失敗改 ocrmac；`vlm`；`ocrmac`（最快、不描述圖表） |
| `EM_LLM_MODEL` | `gemma4:e4b` | 回答用的模型；中文品質不夠可改 `qwen3:14b` |
| `EM_RERANK_ENABLED` | `true` | 關掉就只用 RRF 排序 |
| `EM_RELEVANCE_THRESHOLD` | `0.02` | Rerank 分數低於此值視為不相關；太常回答「找不到」就調低 |
| `EM_CONTEXT_TOP_K` | `6` | 放進提示詞的 chunk 數 |
| `EM_LLM_NUM_CTX` | `8192` | LLM 上下文長度 |
| `EM_DESCRIBE_PICTURES` | `true` | 文字型文件裡的圖片是否交給 VLM 描述（關掉可大幅加速） |
| `EM_SCANNED_PAGE_MIN_CHARS` | `20` | PDF 頁面文字少於此字數視為掃描頁 |
| `EM_CHUNK_STRATEGY` | `structure` | 切塊策略：`structure`（依章節結構）、`recursive`（遞迴切分）、`fixed`（固定長度）；改了之後要重新索引 |
| `EM_CHUNK_SIZE` / `EM_CHUNK_OVERLAP` | `800` / `120` | 切塊大小（字元） |
| `EM_EVAL_JUDGE_MODEL` | 同 `EM_LLM_MODEL` | RAGAS 評審模型；有更大的模型可指定，評分會更準 |
| `EM_EVAL_JUDGE_MODE` | `json_schema` | 評審的結構化輸出方式；評分常失敗時改 `json` 或 `md_json` |
| `EM_MAX_UPLOAD_MB` | `200` | 單檔上限 |

## 評測

評測用來回答兩個問題：**檢索有沒有找到對的段落**、**回答有沒有忠於資料**。第一次使用：

```bash
uv sync --extra eval     # 安裝 RAGAS（只有評測需要）
```

### 在前端操作

「評測」頁分三個分頁：

1. **評測集**：按「自動出題」，選知識庫與題數。LLM 會從文件抽段落出題，每題附標準答案與逐字原文出處；另外產生幾題知識庫裡沒有答案的題目，用來測拒答。題目可以直接在表格裡修改、刪除、新增。「加入有評價的回答」會把聊天中按過讚／倒讚的問題加進來（按讚的回答當標準答案）。
2. **執行評測**：勾選要跑的項目後開始，在背景執行，可以切到其他頁面。
3. **報告**：表格與長條圖比較各種設定，可下載 Markdown。

### 用指令

```bash
uv run enterprise-mind eval generate --kb 人資 -n 30 --name hr      # 出題
uv run enterprise-mind eval run --name hr --chunking                 # 全部評測，含 Chunking 比較
uv run enterprise-mind eval run --name hr --no-answers               # 只評檢索（幾秒鐘）
```

報告存在 `data/eval/reports/`（JSON＋Markdown），評測集存在 `data/eval/testsets/*.jsonl`，可以手動編輯或加進版控。

### 指標說明

| 指標 | 意思 |
| --- | --- |
| Hit@k | 標準答案的原文出處出現在前 k 名的比例 |
| MRR@10 | 原文出處名次倒數的平均；越接近 1，代表越常排第一 |
| 作答率 | 有答案的題目，系統沒有誤答「找不到」的比例 |
| 拒答正確率 | 沒有答案的題目，系統正確回答「找不到」的比例 |
| 引用率 | 作答時至少附一個來源的比例 |
| 原文出處命中率 | 最後送進 LLM 的資料中包含原文出處的比例 |
| Faithfulness | 回答裡的每個陳述能否在檢索內容中找到依據（幻覺越少越高） |
| Answer Relevancy | 回答是否切題 |
| Context Precision／Recall | 相關內容是否排在前面／標準答案需要的資訊是否都有被檢索到 |

檢索命中是用「原文出處」做文字比對，不是比 chunk 編號，所以同一份評測集可以公平比較不同的切塊策略（出處被切成兩半時，只要大部分落在同一塊就算命中）。

**注意**：自動出題的題目是從單一段落出的，比真實問題簡單，數字會偏高。正式比較前，建議人工檢查題目，並加入一些實際使用者會問的問題。RAGAS 用本機小模型當評審也會有誤差，適合用來比較不同設定，不適合當絕對分數。

## 疑難排解

**`ModuleNotFoundError: No module named 'enterprise_mind'`**

專案放在 iCloud 同步的資料夾（桌面、文件）裡，iCloud 會把 `.venv` 中的 `.pth` 檔標成隱藏，新版 Python 會略過它（[uv #16977](https://github.com/astral-sh/uv/issues/16977)）。把專案搬到不同步的位置：

```bash
docker compose down                       # 在舊位置先停掉 Qdrant
mv ~/Desktop/Projects/enterprise-mind ~/Projects/
cd ~/Projects/enterprise-mind
rm -rf .venv && uv sync
```

暫時的解法是 `chflags -R nohidden .venv`，但下次 uv 重新安裝時又會發生。

**`git pull` 顯示「偏離的分支」**

本機的 main 有 GitHub 沒有的 commit。如果不需要保留：`git fetch origin && git reset --hard origin/main`（`.env`、`data/`、`.venv` 不受影響）。

**文件一直停在處理中**

處理到一半時中斷了 worker，下次執行 `uv run enterprise-mind` 時會自動重新處理。

## 開發

```bash
uv run pytest          # 測試不需要 Ollama、Qdrant 或 Docker
uv run ruff check .
uv run ruff format .
```

測試使用 Qdrant 記憶體模式、假的 Ollama 客戶端與 Reranker、Huey 立即模式，涵蓋解析（Docling、掃描頁偵測、Excel、圖片 OCR）、切塊、上傳去重、更新版本、刪除、重新索引、失敗重試、BM25 斷詞、混合檢索、Rerank 門檻、引用解析、找不到時不呼叫 LLM、多輪改寫、串流 API 與對話紀錄，以及三種切塊策略、自動出題、檢索與 Chunking 評測、回答評測（RAGAS 以假評審代替）。

### 從里程碑 1 升級

里程碑 1 入庫的文件沒有 BM25 索引，升級後對每個知識庫執行一次重新索引（前端「文件管理」→「整個知識庫重新索引」，或 `POST /knowledge-bases/{id}/reindex`）。

## 專案結構

```
src/enterprise_mind/
├── config.py          # 設定（EM_ 環境變數）
├── db.py              # SQLAlchemy：KnowledgeBase、Document（含狀態）
├── storage.py         # 上傳檔落地與 hash
├── ollama.py          # Ollama 客戶端（VLM 對話、embedding）
├── parsing/
│   ├── pdf.py         # 掃描頁偵測、文字頁 Docling、掃描頁 OCR
│   ├── docling_parser.py
│   ├── office.py      # Word、Excel、圖片
│   ├── ocr.py         # VLM OCR、ocrmac 備案、圖表描述
│   └── base.py        # Block 資料結構、Markdown 轉區塊
├── chunking.py        # 切塊策略：structure / recursive / fixed
├── sparse.py          # BM25 稀疏向量（jieba＋OpenCC）
├── vectorstore.py     # Qdrant（dense、sparse、混合檢索）
├── reranker.py        # bge-reranker-v2-m3
├── rag.py             # 問題改寫、檢索、Rerank、引用回答
├── ingest.py          # 入庫管線（狀態流轉）
├── tasks.py           # Huey 任務
├── evaluation/        # 評測：出題、命中判斷、檢索、Chunking 比較、回答＋RAGAS、報告
├── api/               # FastAPI（main.py 文件／知識庫，chat.py 問答，evaluation.py 評測）
├── ui/                # Streamlit 前端（views/ 下四頁）
├── launcher.py        # 一鍵啟動
└── cli.py             # enterprise-mind [start] | api | worker | ui | check | download-models | eval
```
