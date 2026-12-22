"""阶段 7B：混合检索（向量 + BM25，RRF 融合）。

放到项目 app/retrieval/hybrid.py。
原理：向量召回 Top-20（语义）+ BM25 召回 Top-20（关键词），
用 RRF（倒数排名融合，score = Σ 1/(60+rank)）合并排序取 Top-K。
BM25 索引在本地内存构建，适合当前数据量；生产环境可迁移到
Milvus 内置 BM25 稀疏向量 + hybrid_search。
"""
import re

import jieba
from rank_bm25 import BM25Okapi

COLLECTION = "knowledge_base"
RECALL_K = 20
RRF_K = 60

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def tokenize(text: str) -> list[str]:
    """中文用 jieba 切词；英文标识符整体保留并小写，避免被切碎。"""
    tokens = [t.strip().lower() for t in jieba.cut(text) if t.strip()]
    tokens += [m.lower() for m in _IDENT.findall(text)]
    return tokens


class HybridRetriever:
    def __init__(self, client, embeddings):
        self.client = client
        self.embeddings = embeddings
        rows = client.query(
            COLLECTION,
            filter="",
            output_fields=["text", "source", "chunk_index"],
            limit=10000,
        )
        self.chunks = rows
        self.bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])

    def search(self, question: str, top_k: int = 4) -> list[dict]:
        # 1) 向量召回
        vec = self.embeddings.embed_query(question)
        dense_hits = self.client.search(
            COLLECTION,
            data=[vec],
            limit=RECALL_K,
            output_fields=["text", "source", "chunk_index"],
        )[0]

        # 2) BM25 召回
        scores = self.bm25.get_scores(tokenize(question))
        bm25_order = sorted(range(len(scores)), key=lambda i: -scores[i])[:RECALL_K]

        # 3) RRF 融合：以 (source, chunk_index) 为块的唯一键
        fused: dict[tuple, dict] = {}

        def add(key, rank, payload):
            entry = fused.setdefault(key, {**payload, "rrf": 0.0})
            entry["rrf"] += 1.0 / (RRF_K + rank)

        for rank, hit in enumerate(dense_hits, start=1):
            e = hit["entity"]
            add(
                (e["source"], e["chunk_index"]),
                rank,
                {"text": e["text"], "source": e["source"],
                 "chunk_index": e["chunk_index"], "dense_score": hit["distance"]},
            )
        for rank, idx in enumerate(bm25_order, start=1):
            if scores[idx] <= 0:
                continue
            r = self.chunks[idx]
            add(
                (r["source"], r["chunk_index"]),
                rank,
                {"text": r["text"], "source": r["source"],
                 "chunk_index": r["chunk_index"], "dense_score": None},
            )

        ranked = sorted(fused.values(), key=lambda x: -x["rrf"])
        return ranked[:top_k]
