"""
模型工厂：提供LLM和Embedding，换供应商只改.env文件
"""
from __future__ import annotations
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from app.core.config import settings

def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        temperature=temperature,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url
    )

def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        base_url=settings.embedding_base_url,

        # 关闭tiktoken长度预检
        check_embedding_ctx_length=False
    )