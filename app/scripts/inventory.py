"""盘点集合里各来源的数据量。"""
from collections import Counter
from app.core.milvus_client import get_milvus_client

client = get_milvus_client()
rows = client.query("knowledge_base", filter="", output_fields=["source"], limit=10000)
counts = Counter(r["source"] for r in rows)
print(f"总块数: {len(rows)}")
for source, n in counts.most_common():
    print(f"  {source}: {n} 块")

