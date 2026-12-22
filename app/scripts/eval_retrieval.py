"""阶段 7A：检索评估。用法：python -m app.scripts.eval_retrieval

读取 eval/eval_set.jsonl，逐题检索 Top-4，输出 Hit@4、MRR，
并扫描不同相似度阈值下「该答的答了 / 该拒的拒了」的准确率。
只依赖项目已有包，不新增依赖。
"""
import json
from pathlib import Path

EVAL_SET = Path("../eval/eval_set.jsonl")
RESULTS = Path("../eval/results.json")
COLLECTION = "knowledge_base"
TOP_K = 4
THRESHOLDS = [0.35, 0.40, 0.45, 0.50, 0.54, 0.60, 0.65]


def first_hit_rank(texts, keywords):
    """返回第一个包含任一期望关键词的块的排名（1 起），没命中返回 None。"""
    if not keywords:
        return None
    lowered = [k.lower() for k in keywords]
    for rank, text in enumerate(texts, start=1):
        body = text.lower()
        if any(k in body for k in lowered):
            return rank
    return None


def summarize(rows):
    """rows: 每题 dict，含 should_answer / top1 / hit_rank。返回指标 dict。"""
    in_scope = [r for r in rows if r["should_answer"]]
    out_scope = [r for r in rows if not r["should_answer"]]
    hit_at_k = (
        sum(1 for r in in_scope if r["hit_rank"]) / len(in_scope) if in_scope else 0.0
    )
    mrr = (
        sum(1 / r["hit_rank"] for r in in_scope if r["hit_rank"]) / len(in_scope)
        if in_scope
        else 0.0
    )
    sweep = []
    for t in THRESHOLDS:
        kept = sum(1 for r in in_scope if r["top1"] >= t)
        rejected = sum(1 for r in out_scope if r["top1"] < t)
        total = len(rows)
        sweep.append(
            {
                "threshold": t,
                "in_kept": f"{kept}/{len(in_scope)}",
                "out_rejected": f"{rejected}/{len(out_scope)}",
                "decision_accuracy": round((kept + rejected) / total, 3) if total else 0,
            }
        )
    return {"hit_at_4": round(hit_at_k, 3), "mrr": round(mrr, 3), "sweep": sweep}


def main():
    from app.core.milvus_client import get_milvus_client

    from app.core.models import get_embeddings

    cases = [
        json.loads(line)
        for line in EVAL_SET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    client = get_milvus_client()
    embeddings = get_embeddings()

    rows = []
    for case in cases:
        vec = embeddings.embed_query(case["question"])
        hits = client.search(
            COLLECTION,
            data=[vec],
            limit=TOP_K,
            output_fields=["text", "source", "chunk_index"],
        )[0]
        texts = [h["entity"]["text"] for h in hits]
        row = {
            "question": case["question"],
            "should_answer": case["should_answer"],
            "top1": round(hits[0]["distance"], 3) if hits else 0.0,
            "hit_rank": first_hit_rank(texts, case.get("expected_keywords", [])),
            "top_sources": [
                f"{h['entity']['source']}#{h['entity']['chunk_index']}" for h in hits
            ],
        }
        rows.append(row)
        mark = "答" if case["should_answer"] else "拒"
        print(
            f"[{mark}] top1={row['top1']:.3f} hit_rank={row['hit_rank']} "
            f"{case['question']}  <- {row['top_sources'][:1]}"
        )

    metrics = summarize(rows)
    print(f"\nHit@4 = {metrics['hit_at_4']}   MRR = {metrics['mrr']}")
    print("阈值扫描（该答保留 / 该拒拦住 / 决策准确率）：")
    for s in metrics["sweep"]:
        print(
            f"  {s['threshold']:.2f}  {s['in_kept']}  {s['out_rejected']}  "
            f"{s['decision_accuracy']}"
        )

    RESULTS.write_text(
        json.dumps({"rows": rows, "metrics": metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n明细已写入 {RESULTS}")


if __name__ == "__main__":
    main()
