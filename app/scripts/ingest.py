import os
import re
import sys
from pathlib import Path
from dotenv import load_dotenv
from pymilvus import MilvusClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.models import get_embeddings

load_dotenv(override=True)
collection_name = "knowledge_base"
MAX_CHUNK = 500

def split_document(text:str) -> list[str]:
    # 切分规则1：按结构切分，按 ===== 分隔行切分
    sections = re.split(r"^={3,}\s*$", text, flags=re.MULTILINE)
    sections = [s.strip() for s in sections if s.strip()]
    # 长块二次切分
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_CHUNK,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    chunks = []
    for section in sections:
        if len(section) <= MAX_CHUNK:
            chunks.append(section)
        else:
            chunks.extend(splitter.split_text(section))
    return chunks

def main():
    if len(sys.argv) < 2:
        print("用法：python -m app.scripts.ingest <文件路径>")
        return

    path = Path(sys.argv[1])
    text = path.read_text(encoding="utf-8")
    chunks = split_document(text)
    # 统计每个块的长度
    length = [len(c) for c in chunks]
    print(f"切分完成: {len(chunks)} 块, 最短 {min(length)}, 最长 {max(length)}, 平均 {sum(length) // len(length)}")

    vectors = get_embeddings().embed_documents(chunks)
    print(f"向量化完成: {len(vectors)} 条, 维度 {len(vectors[0])}")

    client = MilvusClient(
        uri=os.getenv("MILVUS_URI"),
    )
    client.use_database("knowledge_base")
    # 幂等性
    client.delete(
        collection_name=collection_name,
        filter=f'source == "{path.name}"'
    )

    data = [
        {
            "text": chunk,
            "vector": vec,
            "source": path.name,
            "chunk_index": i,
        } for i, (chunk,vec) in enumerate(zip(chunks, vectors))
    ]
    result = client.insert(collection_name=collection_name, data=data)
    print(f"入库完成: {result['insert_count']} 条, 来源 {path.name}")

if __name__ == "__main__":
    main()