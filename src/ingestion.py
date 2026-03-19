import os
import re
import json
import uuid
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple
 
from dotenv import load_dotenv
from tqdm import tqdm
import pymupdf4llm
import fitz  # PyMuPDF，用于按页提取页码
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
 
 
load_dotenv()
 
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "enterprise_kb")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
RECREATE_COLLECTION = os.getenv("RECREATE_COLLECTION", "false").lower() == "true"
 
DATA_DIR = Path("data")
ARTIFACT_DIR = Path("artifacts")
PARENT_STORE_PATH = ARTIFACT_DIR / "parents.jsonl"
 
TARGET_CHARS = 900
MAX_CHARS = 1200
OVERLAP_CHARS = 120
UPSERT_BATCH_SIZE = 64
 
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
 
client = QdrantClient(url=QDRANT_URL)
embedder = TextEmbedding(EMBEDDING_MODEL)
 
 
# ── 改动1：按页提取，保留页码元数据 ──────────────────────────────────────
def extract_pages_from_pdf(pdf_path: Path) -> List[Dict]:
    """
    按页提取文本，每页保留页码。
    同时检测疑似扫描件（文本量极少）。
    返回: [{"page": int, "text": str}, ...]
    """
    pages = []
    scanned_pages = 0
 
    with fitz.open(str(pdf_path)) as doc:
        for page_num, page in enumerate(doc, start=1):
            # 改动2：list append 替代字符串拼接，大PDF更稳
            lines = []
            for block in page.get_text("blocks"):
                if block[6] == 0:  # 只取文字block，跳过图片block
                    lines.append(block[4])
            text = "".join(lines).strip()
 
            if not text or len(text) < 30:
                scanned_pages += 1
                continue
 
            pages.append({"page": page_num, "text": text})
 
    if scanned_pages > 0:
        print(f"  ⚠️  疑似扫描件页面：{scanned_pages} 页已跳过（预留OCR扩展接口）")
        # OCR扩展接口预留：如需OCR，在此处调用 ocr_page(page) 替代
 
    return pages
 
 
def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()
 
 
def split_markdown_into_sections(md_text: str) -> List[Dict]:
    """按Markdown标题切分parent sections"""
    lines = md_text.splitlines()
    sections = []
    current_title = "Document"
    current_lines = []
    header_pattern = re.compile(r"^(#{1,6})\s+(.*)$")
 
    for line in lines:
        m = header_pattern.match(line.strip())
        if m:
            if current_lines:
                sections.append({
                    "title": current_title,
                    "content": "\n".join(current_lines).strip()
                })
            current_title = m.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)
 
    if current_lines:
        sections.append({
            "title": current_title,
            "content": "\n".join(current_lines).strip()
        })
 
    return [s for s in sections if s["content"].strip()]
 
 
def split_long_text(text: str,
                    target_chars: int = TARGET_CHARS,
                    max_chars: int = MAX_CHARS,
                    overlap_chars: int = OVERLAP_CHARS) -> List[str]:
    """轻量chunking：段落→句子→硬切，带overlap"""
    text = normalize_text(text)
    if not text:
        return []
 
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
 
    def flush():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
            current = ""
 
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
 
        if len(candidate) <= target_chars:
            current = candidate
            continue
 
        if current:
            flush()
 
        if len(para) <= max_chars:
            current = para
            continue
 
        sentences = re.split(r"(?<=[。！？!?\.])\s+", para)
        sentence_buf = ""
 
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
 
            cand = f"{sentence_buf} {sent}".strip() if sentence_buf else sent
 
            if len(cand) <= target_chars:
                sentence_buf = cand
            else:
                if sentence_buf:
                    chunks.append(sentence_buf.strip())
 
                if len(sent) > max_chars:
                    start = 0
                    while start < len(sent):
                        end = min(start + max_chars, len(sent))
                        piece = sent[start:end].strip()
                        if piece:
                            chunks.append(piece)
                        if end == len(sent):
                            break
                        start = max(0, end - overlap_chars)
                    sentence_buf = ""
                else:
                    sentence_buf = sent
 
        if sentence_buf.strip():
            current = sentence_buf.strip()
 
    if current.strip():
        flush()
 
    final_chunks = []
    for i, chunk in enumerate(chunks):
        if i == 0:
            final_chunks.append(chunk)
            continue
        prev_tail = chunks[i - 1][-overlap_chars:]
        merged = f"{prev_tail}\n{chunk}".strip()
        final_chunks.append(merged)
 
    return final_chunks
 
 
def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()
 
 
def build_records_for_pdf(pdf_path: Path) -> Tuple[List[Dict], List[Dict]]:
    """
    改动1体现：每个child chunk现在带有page_start元数据，支持溯源到页码。
    """
    # 用pymupdf4llm提取Markdown结构（用于section切分）
    md_text = pymupdf4llm.to_markdown(str(pdf_path))
    md_text = normalize_text(md_text)
 
    if not md_text:
        return [], []
 
    # 同时按页提取，建立页码映射（用于child payload）
    pages = extract_pages_from_pdf(pdf_path)
    if not pages:
        print(f"  ⚠️  {pdf_path.name} 全部页面疑似扫描件，已跳过")
        return [], []
 
    # 建立文本→页码的粗略映射（取第一页作为起始页）
    full_text_by_page = {p["page"]: p["text"] for p in pages}
 
    sections = split_markdown_into_sections(md_text)
    parent_records = []
    child_records = []
 
    for sec_idx, section in enumerate(sections):
        section_title = section["title"]
        section_text = section["content"].strip()
        if not section_text:
            continue
 
        parent_id = stable_hash(
            f"{pdf_path.name}|{sec_idx}|{section_title}|{section_text[:200]}"
        )
 
        # 粗略估算section对应的起始页（找第一个包含section文本片段的页）
        page_start = None
        snippet = section_text[:50].strip()
        for page_num, page_text in full_text_by_page.items():
            if snippet in page_text:
                page_start = page_num
                break
 
        parent_records.append({
            "parent_id": parent_id,
            "source": pdf_path.name,
            "section_index": sec_idx,
            "section_title": section_title,
            "page_start": page_start,
            "content": section_text
        })
 
        child_chunks = split_long_text(section_text)
        # 过滤空chunk
        child_chunks = [c for c in child_chunks if c.strip()]
 
        for child_idx, chunk in enumerate(child_chunks):
            child_id = stable_hash(f"{parent_id}|{child_idx}|{chunk[:200]}")
            child_records.append({
                "id": child_id,
                "text": chunk,
                "source": pdf_path.name,
                "section_title": section_title,
                "section_index": sec_idx,
                "parent_id": parent_id,
                "chunk_index": child_idx,
                "page_start": page_start  # 带页码到child payload
            })
 
    return parent_records, child_records
 
 
def infer_vector_size() -> int:
    sample_vec = next(embedder.embed(["测试向量维度"]))
    return int(len(sample_vec))
 
 
def ensure_collection():
    existing = [c.name for c in client.get_collections().collections]
    vector_size = infer_vector_size()
 
    if RECREATE_COLLECTION and COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        existing.remove(COLLECTION_NAME)
        print(f"Deleted existing collection: {COLLECTION_NAME}")
 
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )
        print(f"Created collection: {COLLECTION_NAME} (dim={vector_size})")
    else:
        print(f"Using existing collection: {COLLECTION_NAME}")
 
 
def write_parent_store(parent_records: List[Dict]):
    """parent存本地JSONL，避免Qdrant payload膨胀"""
    with PARENT_STORE_PATH.open("w", encoding="utf-8") as f:
        for rec in parent_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved {len(parent_records)} parent records → {PARENT_STORE_PATH}")
 
 
def upsert_child_records(child_records: List[Dict]):
    if not child_records:
        print("No child records to upsert.")
        return
 
    texts = [r["text"] for r in child_records]
    vectors = list(embedder.embed(texts))
 
    points = []
    for record, vector in zip(child_records, vectors):
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, record["id"])),
                vector=vector.tolist(),
                payload={
                    "text": record["text"],
                    "source": record["source"],
                    "section_title": record["section_title"],
                    "section_index": record["section_index"],
                    "parent_id": record["parent_id"],
                    "chunk_index": record["chunk_index"],
                    "page_start": record["page_start"]  # 页码写入Qdrant payload
                }
            )
        )
 
    for i in range(0, len(points), UPSERT_BATCH_SIZE):
        batch = points[i:i + UPSERT_BATCH_SIZE]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
 
    print(f"Upserted {len(points)} child chunks → {COLLECTION_NAME}")
 
 
def ingest_folder(folder_path: Path):
    import time
    start_time = time.time()
 
    pdf_files = sorted(folder_path.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found under: {folder_path}")
        return
 
    ensure_collection()
 
    all_parent_records = []
    all_child_records = []
    skipped = []
 
    for pdf_path in tqdm(pdf_files, desc="Ingesting PDFs"):
        print(f"\nProcessing: {pdf_path.name}")
        try:
            parent_records, child_records = build_records_for_pdf(pdf_path)
            if not parent_records or not child_records:
                print(f"  Skipped: {pdf_path.name}")
                skipped.append(pdf_path.name)
                continue
 
            all_parent_records.extend(parent_records)
            all_child_records.extend(child_records)
            print(
                f"  ✓ {len(parent_records)} parent sections, "
                f"{len(child_records)} child chunks"
            )
        except Exception as e:
            print(f"  ✗ Failed: {pdf_path.name} → {e}")
            skipped.append(pdf_path.name)
 
    write_parent_store(all_parent_records)
    upsert_child_records(all_child_records)
 
    elapsed = time.time() - start_time
    print("\n" + "="*50)
    print(f"Done in {elapsed:.1f}s")
    print(f"Processed : {len(pdf_files) - len(skipped)} files")
    print(f"Skipped   : {len(skipped)} files {skipped if skipped else ''}")
    print(f"Parents   : {len(all_parent_records)}")
    print(f"Children  : {len(all_child_records)}")
    print("="*50)
 
 
if __name__ == "__main__":
    ingest_folder(DATA_DIR)
 