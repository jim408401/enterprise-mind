"""Test sets: format, storage, and automatic question generation from a knowledge base.

Each item is one JSON line (JSONL):
- question: the question
- reference: the reference answer (used by RAGAS context recall / precision)
- evidence: a passage from the source that answers the question; used to decide whether
  retrieval hit, independently of chunking, so strategies can be compared
- answerable: false means the knowledge base has no answer and the system should say so
"""

from __future__ import annotations

import json
import logging
import random
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path

from ..services import Services
from .matching import evidence_in_text

log = logging.getLogger(__name__)

Progress = Callable[[str], None]

_NAME_RE = re.compile(r"^[\w\-\u4e00-\u9fff]{1,60}$")


@dataclass
class TestItem:
    __test__ = False  # keep pytest from collecting this class

    question: str
    reference: str = ""
    evidence: str = ""
    answerable: bool = True
    document_id: str = ""
    filename: str = ""
    page: int | None = None
    kb_id: str = ""
    source: str = "manual"  # generated | negative | feedback | manual
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    @classmethod
    def from_dict(cls, d: dict) -> TestItem:
        names = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in names and v is not None}
        if "page" in clean:
            try:
                clean["page"] = int(clean["page"]) if clean["page"] != "" else None
            except (TypeError, ValueError):
                clean["page"] = None
        if "answerable" in clean and isinstance(clean["answerable"], str):
            clean["answerable"] = clean["answerable"].lower() not in ("false", "0", "no", "否")
        for k in ("question", "reference", "evidence", "filename", "kb_id", "document_id"):
            if k in clean:
                clean[k] = str(clean[k]).strip()
        return cls(**clean)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- Storage ----------------


def valid_name(name: str) -> bool:
    return bool(_NAME_RE.match(name))


def testset_path(eval_dir: Path, name: str) -> Path:
    if not valid_name(name):
        raise ValueError("Test set names may only contain letters, digits, underscores and hyphens")
    return eval_dir / "testsets" / f"{name}.jsonl"


def save_testset(eval_dir: Path, name: str, items: Sequence[TestItem]) -> Path:
    path = testset_path(eval_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for it in items:
            if it.question.strip():
                f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def load_testset(eval_dir: Path, name: str) -> list[TestItem]:
    path = testset_path(eval_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"Test set not found: {name}")
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(TestItem.from_dict(json.loads(line)))
    return items


def list_testsets(eval_dir: Path) -> list[dict]:
    folder = eval_dir / "testsets"
    if not folder.exists():
        return []
    out = []
    for p in sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        items = load_testset(eval_dir, p.stem)
        out.append(
            {
                "name": p.stem,
                "items": len(items),
                "answerable": sum(1 for i in items if i.answerable),
                "with_evidence": sum(1 for i in items if i.evidence),
                "updated_at": datetime.fromtimestamp(p.stat().st_mtime, UTC).isoformat(),
            }
        )
    return out


# ---------------- Generation ----------------

QUESTION_PROMPT = """You write evaluation questions for a company knowledge base. From the document excerpt below, write one question that tests whether a Q&A system can find and answer it correctly.

Rules:
1. Ask something a colleague would really ask. It must be answerable from this excerpt alone, with a specific answer (a rule, number, procedure, name or condition).
2. The question must stand on its own: never write "this passage", "the text above", "this document" or similar; name the topic instead.
3. answer: the reference answer in one to three sentences.
4. evidence: copy, word for word, the sentence or passage from the excerpt that best supports the answer (20-150 characters). Do not paraphrase.
5. If the excerpt is only a table of contents, header/footer, references or has no real content, set question to an empty string.
6. Write the question and answer in the same language as the excerpt.

File: {filename}
Excerpt:
\"\"\"
{text}
\"\"\"

Output JSON only: {{"question": "...", "answer": "...", "evidence": "..."}}"""

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["question", "answer", "evidence"],
}

NEGATIVE_PROMPT = """These are the file names in a company knowledge base:
{filenames}

Write {n} questions that these documents certainly cannot answer, to test whether a Q&A system honestly says it cannot find an answer.
- Make them sound like real questions a colleague might ask (other departments' rules, outside news, numbers never mentioned), but unrelated to the topics above.
- Write them in the same language as the file names.

Output JSON only: {{"questions": ["...", "..."]}}"""

NEGATIVE_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}

_BAD_QUESTION = re.compile(
    r"本段|上文|以上|這份文件|此文件|本文件|該段|片段|this (passage|excerpt|document|text)|the (passage|excerpt|text) above",
    re.IGNORECASE,
)


def _sample_chunks(services: Services, kb_ids: Sequence[str], n: int, seed: int) -> list[dict]:
    """Sample chunks evenly, round-robin across documents, so large files do not dominate."""
    from qdrant_client import models

    vs = services.vectors
    vs.ensure_collection()
    flt = models.Filter(
        must=[models.FieldCondition(key="kb_id", match=models.MatchAny(any=list(kb_ids)))]
    )
    by_doc: dict[str, list[dict]] = {}
    offset = None
    while True:
        points, offset = vs.client.scroll(
            vs.collection, scroll_filter=flt, limit=256, offset=offset, with_payload=True
        )
        for p in points:
            pl = p.payload or {}
            text = pl.get("text", "")
            # skip excerpts that are too short or mostly symbols / page numbers
            if len(text) < 60 or len(re.findall(r"[\w\u4e00-\u9fff]", text)) < 30:
                continue
            by_doc.setdefault(pl.get("document_id", ""), []).append(pl)
        if offset is None:
            break
    rng = random.Random(seed)
    for chunks in by_doc.values():
        rng.shuffle(chunks)
    picked: list[dict] = []
    docs = list(by_doc.values())
    rng.shuffle(docs)
    while len(picked) < n and any(docs):
        for chunks in docs:
            if chunks and len(picked) < n:
                picked.append(chunks.pop())
    return picked


def generate_items(
    services: Services,
    kb_ids: Sequence[str],
    n: int = 20,
    n_negative: int = 3,
    seed: int = 42,
    on_progress: Progress | None = None,
) -> list[TestItem]:
    """Generate questions with the LLM; each carries evidence verified against the source text."""
    progress = on_progress or (lambda _m: None)
    # oversample: some excerpts fail (TOC pages, evidence mismatch)
    pool = _sample_chunks(services, kb_ids, int(n * 1.6) + 2, seed)
    if not pool:
        raise ValueError(
            "No usable content in the knowledge base; upload and process documents first"
        )

    items: list[TestItem] = []
    seen: set[str] = set()
    for i, chunk in enumerate(pool):
        if len(items) >= n:
            break
        progress(f"Generating questions ({len(items)}/{n}, read {i + 1} passages)")
        text = chunk.get("text", "")[:2400]
        prompt = QUESTION_PROMPT.format(filename=chunk.get("filename", ""), text=text)
        try:
            out = services.ollama.chat_json([{"role": "user", "content": prompt}], QUESTION_SCHEMA)
        except Exception as exc:  # noqa: BLE001 - try the next excerpt
            log.warning("Question generation failed: %s", exc)
            continue
        q = str(out.get("question", "")).strip()
        ans = str(out.get("answer", "")).strip()
        ev = str(out.get("evidence", "")).strip()
        if not q or not ans or len(q) < 6 or _BAD_QUESTION.search(q) or q in seen:
            continue
        if not ev or not evidence_in_text(ev, text):
            log.info("Evidence not found in source, skipped: %s", q)
            continue
        seen.add(q)
        items.append(
            TestItem(
                question=q,
                reference=ans,
                evidence=ev,
                document_id=chunk.get("document_id", ""),
                filename=chunk.get("filename", ""),
                page=chunk.get("page_start"),
                kb_id=chunk.get("kb_id", ""),
                source="generated",
            )
        )

    if n_negative > 0:
        progress("Generating unanswerable questions")
        names = sorted({c.get("filename", "") for c in pool if c.get("filename")})
        prompt = NEGATIVE_PROMPT.format(filenames="\n".join(f"- {x}" for x in names), n=n_negative)
        try:
            out = services.ollama.chat_json([{"role": "user", "content": prompt}], NEGATIVE_SCHEMA)
            for q in [str(x).strip() for x in out.get("questions", [])][:n_negative]:
                if q and q not in seen:
                    seen.add(q)
                    items.append(TestItem(question=q, answerable=False, source="negative"))
        except Exception as exc:  # noqa: BLE001
            log.warning("Generating unanswerable questions failed: %s", exc)
    return items
