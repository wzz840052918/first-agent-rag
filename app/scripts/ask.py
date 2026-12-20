"""
检索问答：问题 -> 向量检索 -> 阈值过滤 -> 带出处的生成/拒答
命令： python -m app.scripts.ask "LangChain中的记忆是什么" --show-hits
"""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from pymilvus import MilvusClient

from app.core.models import get_embeddings, get_llm

load_dotenv()
Collection_name = 'knowledge_base'

PROMPT_TEMPLATE = """
你是一个知识库的助手，你需要根据用户的问题，从知识库中检索出相关的信息，并给出回答。
规则：
1. 参考资料里没有的信息，不要补充、不要猜测。
2. 每个关键结论后面标注出处编号，如 [1]。
3. 如果参考资料不足以回答，直接回复：知识库中没有足够信息回答这个问题。

参考资料：
{context}

问题：{question}
回答："""

# 搜索
def search(question: str, top_k: int = 4) -> list[dict]:
    """把问题向量化，再Milvus中取最近的top_k个"""
    question_vector = get_embeddings().embed_query(question)
    client = MilvusClient(uri=os.getenv("MILVUS_URI"))
    client.use_database("knowledge_base")
    # milvus查询
    results = client.search(
        collection_name=Collection_name,
        data=[question_vector],
        limit=top_k,
        output_fields=['text','source','chunk_index'],
        search_params={"metric_type": "COSINE", "params": {"ef": 64}}
    )
    hits = []
    # 处理结果
    for hit in results[0]:
        entity = hit.get("entity", {})
        hits.append(
            {
                "score": hit.get("distance", 0.0),
                "text": entity.get("text", ""),
                "source": entity.get("source", "未知来源"),
                "chunk_index": entity.get("chunk_index", -1)
            }
        )
    return hits


def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(f"{i}. {hit['text']} (来源: {hit['source']}, 位置: {hit['chunk_index']})")
    return "\n\n".join(blocks)

def main() -> None:
    parser = argparse.ArgumentParser(description="检索问答")
    parser.add_argument("question", help="问题")
    parser.add_argument("--k", "--top-k", type=int, default=4, help="返回的结果数")
    parser.add_argument("--threshold", type=float, default=0.35, help="相似度下限，低于它的块丢弃；先观察分数再校准")
    parser.add_argument("--show-hits", action="store_true", help="打印召回明细")

    args = parser.parse_args()

    # 执行检索
    hits = search(args.question, args.k)
    if args.show_hits:
        print(f"召回明细：")
        for hit in hits:
            preview = hit["text"].replace("\n", " ")[:60]
            print(f"{hit['score']:.3f} {hit['text']} (来源: {hit['source']}, 位置: {hit['chunk_index']})")

    # 筛选大于指定相似度下限的向量集合
    kept = [h for h in hits if h["score"] >= args.threshold]
    if not kept:
        top = f"{hits[0]['score']:.3f}" if hits else "无"
        print(f"知识库中没有足够信息回答这个问题。（最高相似度：{top}，阈值：{args.threshold}）")
        return

    # 组装Prompt
    prompt = PROMPT_TEMPLATE.format(
        context = format_context(kept), question=args.question
    )

    # 调用LLM生成回答
    answer = get_llm().invoke(prompt).content
    print("最终答案：",answer)
    print("\n出处：")
    for i, hit in enumerate(kept, start=1):
        print(f"[{i}] {hit['source']}，块序号 {hit['chunk_index']}，相似度 {hit['score']:.3f}")

if __name__ == "__main__":
    main()