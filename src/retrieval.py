import os
import json
from pathlib import Path
from typing import List, Dict

from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
import cohere
import jieba

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "enterprise_kb")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PARENT_STORE_PATH = Path("artifacts/parents.jsonl")

TOP_K_DENSE = 20
TOP_K_BM25 = 20
TOP_K_RRF = 10
TOP_K_RERANK = 3
RRF_K = 60

client = QdrantClient(url=QDRANT_URL)
embedder = TextEmbedding(EMBEDDING_MODEL)
co = cohere.Client(COHERE_API_KEY) if COHERE_API_KEY else None

_PARENT_STORE_CACHE = None


def load_parent_store() -> Dict[str, Dict]:
    """加载本地 parent store，并做进程内缓存。"""
    global _PARENT_STORE_CACHE
    if _PARENT_STORE_CACHE is not None:
        return _PARENT_STORE_CACHE

    parents = {}
    if not PARENT_STORE_PATH.exists():
        _PARENT_STORE_CACHE = parents
        return parents

    with PARENT_STORE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            parents[rec["parent_id"]] = rec

    _PARENT_STORE_CACHE = parents
    return parents


def dense_search(query: str, top_k: int = TOP_K_DENSE) -> List[Dict]:
    """Dense 语义检索。"""
    query_vector = list(embedder.embed([query]))[0].tolist()

    # 不同版本 qdrant-client 兼容处理
    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True
        )
        results = response.points
    else:
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True
        )

    return [
        {
            "id": str(hit.id),
            "text": hit.payload.get("text", ""),
            "source": hit.payload.get("source", ""),
            "section_title": hit.payload.get("section_title", ""),
            "parent_id": hit.payload.get("parent_id", ""),
            "page_start": hit.payload.get("page_start"),
            "dense_score": float(hit.score),
        }
        for hit in results
    ]


def bm25_search(query: str, top_k: int = TOP_K_BM25) -> List[Dict]:
    """
    BM25 关键词检索：
    从 Qdrant 最多拉取 10000 条 child chunks，做本地 BM25。
    """
    all_points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=10000,
        with_payload=True,
        with_vectors=False
    )

    if not all_points:
        return []

    corpus = [p.payload.get("text", "") for p in all_points]
    tokenized_corpus = [list(jieba.cut(text)) for text in corpus]
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = list(jieba.cut(query))
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    return [
        {
            "id": str(all_points[i].id),
            "text": all_points[i].payload.get("text", ""),
            "source": all_points[i].payload.get("source", ""),
            "section_title": all_points[i].payload.get("section_title", ""),
            "parent_id": all_points[i].payload.get("parent_id", ""),
            "page_start": all_points[i].payload.get("page_start"),
            "bm25_score": float(scores[i]),
        }
        for i in top_indices
    ]


def rrf_fusion(
    dense_results: List[Dict],
    bm25_results: List[Dict],
    top_k: int = TOP_K_RRF
) -> List[Dict]:
    """RRF 融合 dense + BM25 两路结果。"""
    scores = {}
    docs = {}

    for rank, doc in enumerate(dense_results):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
        docs[doc_id] = {**docs.get(doc_id, {}), **doc}

    for rank, doc in enumerate(bm25_results):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)
        docs[doc_id] = {**docs.get(doc_id, {}), **doc}

    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]

    fused = []
    for doc_id in sorted_ids:
        item = docs[doc_id].copy()
        item["rrf_score"] = scores[doc_id]
        fused.append(item)

    return fused


def rerank(query: str, candidates: List[Dict], top_k: int = TOP_K_RERANK) -> List[Dict]:
    """Cohere rerank。若没配置 key，则直接返回前 top_k。"""
    if not candidates:
        return []

    if not co:
        return candidates[:top_k]

    texts = [c["text"] for c in candidates]
    response = co.rerank(
        model="rerank-multilingual-v3.0",
        query=query,
        documents=texts,
        top_n=top_k
    )

    reranked = []
    for hit in response.results:
        doc = candidates[hit.index].copy()
        doc["rerank_score"] = float(hit.relevance_score)
        reranked.append(doc)

    return reranked


def get_parent_context(candidates: List[Dict], parent_store: Dict[str, Dict]) -> List[Dict]:
    """
    用 child 的 parent_id 找 parent 全文。
    同时按 parent_id 去重，避免多个 child 命中同一 parent 导致重复。
    """
    enriched = []
    seen_parent_ids = set()

    for doc in candidates:
        parent_id = doc.get("parent_id", "")
        if parent_id in seen_parent_ids:
            continue
        seen_parent_ids.add(parent_id)

        parent = parent_store.get(parent_id, {})
        item = doc.copy()
        item["parent_content"] = parent.get("content", doc.get("text", ""))
        item["section_title"] = parent.get("section_title", doc.get("section_title", ""))
        item["page_start"] = parent.get("page_start", doc.get("page_start"))
        enriched.append(item)

    return enriched


def retrieve(query: str) -> List[Dict]:
    """
    完整检索链路：
    Dense + BM25 -> RRF -> Cohere rerank -> parent 回溯
    """
    parent_store = load_parent_store()

    dense_results = dense_search(query)
    bm25_results = bm25_search(query)
    fused_results = rrf_fusion(dense_results, bm25_results)
    reranked_results = rerank(query, fused_results)
    final_results = get_parent_context(reranked_results, parent_store)

    return final_results


if __name__ == "__main__":
    query = "员工请假需要什么流程"
    results = retrieve(query)

    print(f"\n查询：{query}")
    print(f"返回 {len(results)} 条结果\n")

    for i, r in enumerate(results, 1):
        print(
            f"[{i}] 来源：{r.get('source', '')} | "
            f"章节：{r.get('section_title', '')} | "
            f"页码：{r.get('page_start', '未知')}"
        )
        print(f"    Dense分数：{r.get('dense_score', 0):.4f}")
        print(f"    BM25分数：{r.get('bm25_score', 0):.4f}")
        print(f"    RRF分数：{r.get('rrf_score', 0):.4f}")
        print(f"    Rerank分数：{r.get('rerank_score', 0):.4f}")
        print(f"    内容片段：{r.get('parent_content', '')[:150]}...")
        print()