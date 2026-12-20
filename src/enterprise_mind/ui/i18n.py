"""UI translations. Source strings are English; `t()` returns the Traditional Chinese version
when the UI language is zh-TW.

The language comes from Settings (ui_language). "auto" follows the browser locale.
"""

from __future__ import annotations

import re

import streamlit as st

from ..labels import metric_label, mode_label, norm_lang, strategy_label  # noqa: F401

ZH: dict[str, str] = {
    # navigation / app
    "Knowledge base": "知識庫",
    "Chat": "知識問答",
    "Upload": "上傳文件",
    "Documents": "文件管理",
    "Evaluation": "評測",
    "Settings": "設定",
    "Backend offline": "後端未啟動",
    "Backend": "後端",
    "User name": "使用者名稱",
    "Used to label uploads and chat history.": "用來標記上傳者與對話紀錄。",
    "Backend: {url}": "後端：{url}",
    "Cannot reach Ollama: {err}": "Ollama 無法連線：{err}",
    "Some models are not installed. Open Settings to pick or download them.": "有模型尚未安裝，請到「設定」選擇或下載。",
    "Open Settings": "前往設定",
    # common
    "Today": "今天",
    "Yesterday": "昨天",
    "Previous 7 days": "過去 7 天",
    "Older": "更早",
    "{name} ({n} documents)": "{name}（{n} 份文件）",
    "Sources ({n})": "引用來源（{n}）",
    "Retrieved passages ({n})": "檢索到的資料（{n}）",
    "Show {n} more results": "顯示其他 {n} 筆檢索結果",
    "relevance {score}": "相關度 {score}",
    "p. {a}": "第 {a} 頁",
    "pp. {a}–{b}": "第 {a}–{b} 頁",
    "sheet {name}": "工作表 {name}",
    "New chat": "新對話",
    "Cancel": "取消",
    "Delete": "刪除",
    "Save": "儲存",
    "Create": "建立",
    "Name": "名稱",
    "Search": "搜尋",
    # status
    "Queued": "排隊中",
    "Parsing": "解析中",
    "OCR": "OCR 中",
    "Describing figures": "描述圖表中",
    "Embedding": "向量化中",
    "Ready": "完成",
    "Failed": "失敗",
    "Running": "執行中",
    "Added": "已加入",
    "Updated to new version": "已更新為新版本",
    "Duplicate, skipped": "重複，已略過",
    "Re-processing": "重新處理",
    "Rejected": "拒絕",
    "Index outdated": "索引過期",
    # dialogs
    "New knowledge base": "新增知識庫",
    "e.g. HR, IT, Product": "例如：人資、IT、產品",
    "Description (optional)": "說明（選填）",
    "What goes in this knowledge base?": "這個知識庫放哪些文件？",
    "Enter a name": "請輸入名稱",
    'Created knowledge base "{name}"': "已建立知識庫「{name}」",
    "Confirm delete": "確認刪除",
    'Delete {kind} "**{name}**"?': "確定要刪除{kind}「**{name}**」嗎？",
    "Related files and vectors are deleted too. This cannot be undone.": "相關的檔案與向量也會一起刪除，無法復原。",
    'Deleted "{name}"': "已刪除「{name}」",
    "knowledge base": "知識庫",
    "document": "文件",
    "Chunks": "切塊",
    "Chunk viewer": "切塊結果",
    "Total": "文件",
    "In progress": "處理中",
    "{file} · {n} chunks": "{file} · 共 {n} 塊",
    "Filter by keyword": "輸入關鍵字篩選",
    "{n} matching chunks": "符合 {n} 塊",
    # chat
    "Delete chat": "刪除對話",
    "No documents yet. Upload a few documents to start asking questions.": "知識庫裡還沒有文件。先上傳幾份文件，就可以開始提問。",
    "Go to Upload": "前往上傳文件",
    "Search in (none selected = all knowledge bases)": "查詢範圍（不選＝全部知識庫）",
    "Thanks for the feedback!": "謝謝回饋！",
    "Feedback cleared": "已取消回饋",
    'Searched for "{q}"': "以「{q}」搜尋",
    "Try rephrasing, adding keywords, or searching all knowledge bases.": "可以試著換個說法、補充關鍵字，或把查詢範圍改成全部知識庫。",
    'What are the key points of "{name}"?': "「{name}」的重點是什麼？",
    "What would you like to know?": "想查什麼？",
    "Searching {kbs} knowledge bases and {docs} documents. Answers cite their sources.": "目前可以從 {kbs} 個知識庫、{docs} 份文件中搜尋，回答會附上出處。",
    "Suggested questions": "建議問題",
    "Searching and thinking…": "檢索與思考中…",
    "Ask a question about your documents": "輸入問題，例如：病假超過三天要附什麼證明？",
    "Searching…": "檢索中…",
    # upload
    "PDF, Word, Excel and images. Scans and images are OCRed automatically; documents become searchable once processed.": "支援 PDF、Word、Excel 與圖片。掃描檔與圖片會自動 OCR，處理完成後就能在知識問答中查詢。",
    "Upload to": "上傳到",
    'No knowledge base yet. Create one first, e.g. "HR" or "IT".': "還沒有知識庫，先建立一個吧，例如「人資」或「IT」。",
    "Drag and drop or browse files (multiple allowed)": "拖曳或選擇檔案（可一次選多個）",
    "Upload {n} files": "上傳 {n} 個檔案",
    "Uploading {n} files…": "上傳 {n} 個檔案…",
    "Added {n} files; processing in the background": "已加入 {n} 個檔案，背景處理中",
    "Last upload": "上次上傳",
    "Processing": "處理進度",
    'Nothing processing. "{kb}" has {n} searchable documents.': "沒有處理中的文件，「{kb}」共有 {n} 份文件可供查詢。",
    "{done} / {total} done": "已完成 {done} / {total} 份",
    "**{file}**: {err} (re-process it from Documents)": "**{file}**：{err}　（可到「文件管理」重新處理）",
    # documents
    "No knowledge base yet. Create one first.": "還沒有知識庫，先建立一個吧。",
    "Knowledge base actions": "知識庫操作",
    "Re-process all documents": "整個知識庫重新處理",
    "Queued for re-processing": "已排入重新處理",
    "Delete knowledge base": "刪除知識庫",
    "Created by {user} · {time}": "建立者 {user} · {time}",
    "Searchable": "可查詢",
    "All": "全部",
    "No matching documents.": "沒有符合的文件。",
    "File": "檔名",
    "Status": "狀態",
    "Pages": "頁數",
    "OCR pages": "OCR 頁",
    "Size": "大小",
    "Uploaded by": "上傳者",
    "Updated": "更新時間",
    "Select a row to view chunks, re-process or delete.": "點選表格中的一列，可以檢視切塊、重新處理或刪除。",
    "View chunks": "檢視切塊",
    "Re-process": "重新處理",
    "Queued {file} for re-processing": "已將 {file} 排入重新處理",
    "{n} documents were indexed with a different embedding model or chunking setting.": "有 {n} 份文件是用不同的 embedding 模型或切塊設定建立索引。",
    "Re-index now": "立即重新索引",
    "Queued {n} documents": "已排入 {n} 份文件",
    # settings page
    "Changes apply immediately to new questions and uploads.": "變更會立即套用到新的提問與上傳。",
    "Models": "模型",
    "Retrieval": "檢索",
    "Chunking": "切塊",
    "Document parsing": "文件解析",
    "Interface": "介面",
    "System": "系統",
    "Chat model": "對話模型",
    "Answers questions and rewrites follow-ups.": "負責回答問題與改寫追問。",
    "Vision model": "視覺模型",
    "Reads scanned pages and describes figures.": "讀取掃描頁並描述圖表。",
    "Embedding model": "Embedding 模型",
    "Turns text into vectors. Changing it requires re-indexing.": "把文字轉成向量；更換後需要重新索引。",
    "Evaluation judge model": "評測評審模型",
    "Used by RAGAS. Empty = chat model.": "RAGAS 評分用；留空＝使用對話模型。",
    "(same as chat model)": "（同對話模型）",
    "not installed": "未安裝",
    "Installed models: {n}": "已安裝模型：{n} 個",
    "Download a model": "下載模型",
    "Model name from the Ollama library, e.g. qwen3:8b": "Ollama 模型名稱，例如 qwen3:8b",
    "Download": "下載",
    "Started downloading {name}": "開始下載 {name}",
    "Downloaded {name}": "{name} 下載完成",
    "Download failed: {err}": "下載失敗：{err}",
    "Temperature": "Temperature",
    "Context window (tokens)": "上下文長度（tokens）",
    "Thinking mode": "思考模式",
    "Lets reasoning models think before answering. Slower.": "讓推理模型先思考再回答，速度較慢。",
    "Use reranker": "使用 Reranker",
    "Re-scores the top candidates with a cross-encoder. More accurate, slightly slower.": "用 cross-encoder 重新評分候選段落，更準確但稍慢。",
    "Reranker model": "Reranker 模型",
    "Hugging Face model id": "Hugging Face 模型名稱",
    "Device": "運算裝置",
    "Candidates per search method": "每種檢索方式的候選數",
    "Candidates after fusion": "融合後保留數",
    "Passages sent to the LLM": "送進 LLM 的段落數",
    "Relevance threshold": "相關度門檻",
    'Below this rerank score a passage is dropped; if none remain, the answer is "not found".': "Rerank 分數低於門檻的段落會被丟掉；全部低於門檻就回答找不到。",
    "Conversation turns used for follow-ups": "追問時參考的對話輪數",
    "Strategy": "策略",
    "Chunk size (characters)": "Chunk 大小（字元）",
    "Overlap (characters)": "重疊（字元）",
    "OCR engine": "OCR 引擎",
    "Describe figures with the vision model": "用視覺模型描述圖表",
    "Minimum figure size (px)": "圖表最小尺寸（px）",
    "Treat a page as scanned below this many characters": "文字少於多少字元視為掃描頁",
    "Changes here apply to new uploads and re-processed documents.": "這裡的變更會套用到新上傳與重新處理的文件。",
    "Language": "語言",
    "Advanced": "進階",
    "Auto (browser)": "自動（跟隨瀏覽器）",
    "Save settings": "儲存設定",
    "Settings saved": "設定已儲存",
    "No changes": "沒有變更",
    "Reset to defaults": "恢復預設值",
    "Settings reset": "已恢復預設值",
    "Platform": "平台",
    "Vector store": "向量資料庫",
    "Data folder": "資料夾",
    "Embedded (local folder)": "內建（本機資料夾）",
    "Ollama is not reachable, so model lists are unavailable. Start Ollama and reload.": "無法連線 Ollama，暫時無法列出模型。請啟動 Ollama 後重新整理。",
    "auto: VLM first, then the built-in engine (Apple Vision on macOS, RapidOCR elsewhere)": "auto：先用視覺模型，失敗時改用內建引擎（macOS 用 Apple Vision，其他系統用 RapidOCR）",
    "Saving will require re-indexing existing documents.": "儲存後需要重新索引既有文件。",
    # evaluation page
    "Measure retrieval and answer quality with a test set: generate questions, run, compare settings. Runs in the background, so you can switch pages.": "用一份評測集量化檢索與回答品質：自動出題 → 執行評測 → 比較不同設定。評測在背景執行，期間可以切到其他頁面。",
    "No knowledge base yet. Create one and upload documents on the Upload page first.": "還沒有知識庫。先到「上傳文件」建立知識庫並上傳文件，才能出題評測。",
    "question generation": "出題",
    "evaluation": "評測",
    '**{status}: {what} "{name}"**': "**{status}：{what}「{name}」**",
    "Waiting for the background worker…": "等待背景 worker 開始處理…",
    "Last job failed: {err}": "上一個工作失敗：{err}",
    "Test sets": "評測集",
    "Run": "執行評測",
    "Reports": "報告",
    "Generate questions": "自動出題",
    "Samples passages and asks the LLM for a question, a reference answer and the source sentence. About 10–30 s per question.": "從知識庫抽出段落，請 LLM 出題並附上標準答案與原文出處。每題約 10–30 秒。",
    "Test set name": "評測集名稱",
    "Letters, digits, underscores and hyphens only": "只能用文字、數字、底線與連字號",
    "Knowledge bases": "知識庫",
    "Answerable questions": "有答案的題數",
    "Unanswerable questions": "無答案的題數",
    "Checks that the system admits when it cannot find an answer": "測試系統會不會老實說找不到",
    "Append to the existing test set": "加到既有評測集後面",
    "Start": "開始出題",
    "Delete test set": "刪除評測集",
    'Delete test set "{name}"? This cannot be undone.': "確定要刪除評測集「{name}」嗎？這個動作無法復原。",
    "Test set": "評測集",
    "{name} ({n} questions)": "{name}（{n} 題）",
    "No test set yet. Generate one first.": "還沒有評測集，先自動出題。",
    "Add rated answers": "加入有評價的回答",
    "Adds chat questions you rated. Thumbs-up answers become the reference answer.": "把聊天中按過讚／倒讚的問題加進評測集。按讚的回答會當作標準答案。",
    "Added {n} questions": "加入 {n} 題",
    "Questions": "題數",
    "With evidence (retrieval-testable)": "有原文出處（可評檢索）",
    "Unanswerable": "無答案題",
    "Edit, delete or add questions directly in the table, then Save. Evidence is the source sentence that answers the question; it decides whether retrieval found the right passage.": "可以直接在表格中修改、刪除或新增題目，改完按「儲存」。「原文出處」是文件中能回答問題的原句，用來判斷有沒有檢索到正確段落。",
    "Question": "問題",
    "Reference answer": "標準答案",
    "Evidence": "原文出處",
    "Answerable": "有答案",
    "Document": "文件",
    "Page": "頁",
    "Source": "來源",
    "Saved {n} questions": "已儲存 {n} 題",
    "Generate a test set in the Test sets tab first.": "先在「評測集」分頁自動出題。",
    "Knowledge base scope": "知識庫範圍",
    "None selected = the knowledge bases the questions came from": "不選＝使用題目所屬的知識庫",
    "**What to run**": "**評測項目**",
    "Retrieval test": "檢索評測",
    "Compares dense, BM25, hybrid and hybrid + rerank by Hit@k and MRR. No LLM calls; fast.": "比較向量、BM25、混合、混合＋Rerank 的 Hit@k 與 MRR；不需呼叫 LLM，很快",
    "Chunking comparison": "Chunking 策略比較",
    "Builds a temporary index per chunking strategy and compares them. Re-embeds documents; slower with many files.": "用三種切塊策略各建一份暫存索引再比較；需要重新向量化，文件多時較久",
    "Answer test": "回答評測",
    "Runs the full pipeline: answer rate, refusal accuracy, citation rate": "實際跑完整問答，計算作答率、拒答正確率、引用率",
    "RAGAS scoring": "RAGAS 評分",
    "Uses the local LLM as a judge for Faithfulness and more. About 1–3 min per question.": "用本機 LLM 當評審計算 Faithfulness 等指標；每題約 1–3 分鐘",
    "Estimated RAGAS time: {a}–{b} minutes (depends on model speed)": "預估時間：RAGAS 約 {a}–{b} 分鐘（依題數與模型速度而定）",
    "Start evaluation": "開始評測",
    "A job is running; start a new one when it finishes.": "已有工作在執行中，完成後才能開始新的評測。",
    "Retrieval ({n} questions)": "檢索評測（{n} 題）",
    "Retrieval mode": "檢索方式",
    "Avg latency (ms)": "平均耗時 (ms)",
    "Hit@k: share of questions whose correct passage is in the top k. MRR: mean reciprocal rank of the correct passage; closer to 1 means it is usually first.": "Hit@k：正確段落出現在前 k 名的比例。MRR：正確段落名次倒數的平均，越接近 1 代表越常排第一。",
    "Chunking strategies ({docs} documents, {size}-char chunks)": "Chunking 策略比較（{docs} 份文件，chunk {size} 字）",
    "Avg chars": "平均字數",
    "All rows use {mode}; only the chunking strategy changes. Hits are judged by the same evidence.": "檢索方式皆為{mode}，只改變切塊策略；以同一份評測集的原文出處判斷是否命中。",
    "Answers ({pos} answerable, {neg} unanswerable)": "回答評測（有答案 {pos} 題、無答案 {neg} 題）",
    "Answer rate": "作答率",
    "Answerable questions not wrongly declined": "有答案的題目沒有誤答「找不到」",
    "Refusal accuracy": "拒答正確率",
    "Unanswerable questions correctly declined": "沒有答案的題目正確回答「找不到」",
    "Citation rate": "引用率",
    "Answers with at least one source": "作答時至少附一個來源",
    "Evidence in context": "原文出處命中率",
    "The reference evidence reached the LLM": "送進 LLM 的資料中包含標準答案的原文出處",
    "Per-question results": "逐題結果",
    "Answer": "回答",
    "Answered": "系統作答",
    "Cited": "引用",
    "Seconds": "秒",
    "Delete report": "刪除報告",
    "Delete this report?": "確定要刪除這份評測報告嗎？",
    "No reports yet. Start one in the Run tab.": "還沒有評測報告。到「執行評測」分頁開始第一次評測。",
    "Report": "報告",
    "Download Markdown": "下載 Markdown",
    "{n} questions · LLM {llm} · Embedding {emb} · Reranker {rr} · Chunking {strategy} {size}": "{n} 題 · LLM {llm} · Embedding {emb} · Reranker {rr} · 切塊 {strategy} {size} 字",
    "off": "未啟用",
    "Report file not found.": "找不到這份報告的檔案。",
}

# Backend progress strings (English) → Chinese, applied with regular expressions.
_PROGRESS_ZH: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^page (\d+)/(\d+)$"), r"第 \1/\2 頁"),
    (re.compile(r"^(\d+)/(\d+) pictures$"), r"\1/\2 張"),
    (re.compile(r"^(\d+) chunks$"), r"\1 塊"),
    (re.compile(r"^Preparing$"), "準備中"),
    (
        re.compile(r"^Generating questions \((\d+)/(\d+), read (\d+) passages\)$"),
        r"出題中（\1/\2，已讀 \3 段）",
    ),
    (re.compile(r"^Generating unanswerable questions$"), "產生知識庫中沒有答案的題目"),
    (re.compile(r"^(\[.*?\] )?Retrieval test (\d+)/(\d+)$"), r"\1檢索評測 \2/\3"),
    (
        re.compile(r"^\[(.*?)\] Chunking and embedding (\d+)/(\d+): (.*)$"),
        r"［\1］切塊與向量化 \2/\3：\4",
    ),
    (
        re.compile(r"^Re-parsing (.*) \(no parse cache yet; one-time\)$"),
        r"重新解析 \1（舊文件沒有解析快取，只需做一次）",
    ),
    (re.compile(r"^Answering (\d+)/(\d+)$"), r"產生回答 \1/\2"),
    (re.compile(r"^RAGAS scoring (\d+)/(\d+)$"), r"RAGAS 評分 \1/\2"),
]


def resolve_language(setting: str | None) -> str:
    if setting in ("en", "zh-TW"):
        return setting
    try:
        locale = st.context.locale or ""
    except Exception:  # noqa: BLE001
        locale = ""
    return norm_lang(locale)


def lang() -> str:
    return st.session_state.get("lang", "en")


def t(text: str, **kw) -> str:
    out = ZH.get(text, text) if lang() == "zh-TW" else text
    return out.format(**kw) if kw else out


def progress_text(msg: str | None) -> str:
    if not msg or lang() != "zh-TW":
        return msg or ""
    for pat, repl in _PROGRESS_ZH:
        if pat.match(msg):
            msg = pat.sub(repl, msg)
            break
    for en, zh in (*_label_pairs("mode"), *_label_pairs("strategy")):
        msg = msg.replace(en, zh)
    return msg


def _label_pairs(kind: str) -> list[tuple[str, str]]:
    from ..labels import MODE_LABELS, STRATEGY_LABELS

    table = MODE_LABELS if kind == "mode" else STRATEGY_LABELS
    return [(table["en"][k], table["zh-TW"][k]) for k in table["en"]]
