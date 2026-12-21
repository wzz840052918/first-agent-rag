import sqlite3

from fastapi import FastAPI, UploadFile
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel
from pymilvus import MilvusClient

from app.agent.graph_agent import build_graph
from app.core.config import settings
from app.core.models import get_embeddings
from app.scripts.ingest import split_document

app = FastAPI(title='我的Agent')

# 持久化记忆
_conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
_saver = SqliteSaver(_conn)
_saver.setup()

graph = build_graph(_saver)


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/chat")
def chat(req: ChatRequest):
    result = graph.invoke(
        {"messages": [HumanMessage(req.message)]},
        config={
            "configurable": {"thread_id": req.thread_id},
            "recursion_limit": 10
        }
    )
    return {"answer": result["messages"][-1].content, "thread_id": req.thread_id}

@app.post("/upload")
async def upload(file: UploadFile):
    text = (await file.read()).decode("utf-8")
    chunks = split_document(text)
    vectors = get_embeddings().embed_documents(chunks)
    client = MilvusClient(uri=settings.milvus_url)
    client.use_database('knowledge_base')
    client.delete(collection_name='knowledge_base', filter=f'source == "{file.filename}"')
    data = [
        {'text': chunk, 'vector': vector, 'source': file.filename, 'chunk_index': i}
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]

    result = client.insert(collection_name='knowledge_base', data=data)
    return {"filename": file.filename, "chunks": len(chunks), "inserted": result['insert_count']}