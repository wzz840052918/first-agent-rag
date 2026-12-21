from app.core.config import settings
from pymilvus import MilvusClient, MilvusException, DataType


def ensure_database(client: MilvusClient, db_name: str) -> None:
    if db_name in client.list_databases():
        return

    try:
        client.create_database(db_name)
    except MilvusException as e:
        # 并发下可能已被其他进程创建，忽略“已存在”错误
        if "already exist" not in str(e).lower():
            raise
def ensure_collection(client: MilvusClient, collection_name: str) -> None:
    if collection_name in client.list_collections():
        return
    else:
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
def get_milvus_client():
    client = MilvusClient(uri=settings.milvus_url)
    db_name = settings.milvus_db
    ensure_database(client, db_name)
    client.use_database(db_name)
    ensure_collection(client, "knowledge_base")
    return client
