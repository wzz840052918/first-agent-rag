import os
from dotenv import load_dotenv
from pymilvus import MilvusClient, DataType

# 加载环境数据
load_dotenv(override=True)

# 初始化Milvus客户端
MILVUS_URL = os.getenv("MILVUS_URI")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN")
if not MILVUS_URL:
    raise RuntimeError("未读取到 MILVUS_URI，请检查项目根目录的 .env 文件")

client = MilvusClient(
    uri=MILVUS_URL,
    token=MILVUS_TOKEN or None,
)

# 创建数据库
db_name = "knowledge_base"
if db_name not in client.list_databases():
    client.create_database(db_name)
client.use_database(db_name)

pass
# 创建集合
collection_name = "knowledge_base"
if client.has_collection(collection_name):
    client.drop_collection(collection_name)
print(f"开始创建集合 {collection_name} ")

# 定义列
schema = client.create_schema()
schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
schema.add_field("text", DataType.VARCHAR, max_length=8192)
schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
schema.add_field("source", DataType.VARCHAR, max_length=512)
schema.add_field("chunk_index", DataType.INT64)

# 增添HNSW索引
index_params = client.prepare_index_params()
index_params.add_index(
    field_name="vector",
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 200}
)
client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)
print(f"集合 {collection_name} 创建成功")

print(client.describe_collection(collection_name=collection_name))
