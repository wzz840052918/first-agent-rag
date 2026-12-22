from __future__ import annotations
from dataclasses import dataclass
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _get(name:str, default: str="") -> str:
    return os.getenv(name, default)

@dataclass(frozen=True)
class Settings:
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str
    embedding_dim: int
    milvus_url: str
    milvus_token: str
    milvus_db: str
    milvus_threshold: float

    @classmethod
    def from_env(cls) -> "Settings":
        llm_key = _get("LLM_API_KEY")
        llm_base_url = _get("LLM_BASE_URL")
        llm_model = _get("LLM_MODEL")
        embedding_key = _get("EMBEDDING_API_KEY")
        embedding_base_url = _get("EMBEDDING_BASE_URL")
        embedding_model = _get("EMBEDDING_MODEL")
        embedding_dim = int(_get("EMBEDDING_DIM", "1024"))
        milvus_url = _get("MILVUS_URI")
        milvus_token = _get("MILVUS_TOKEN")
        milvus_db = _get("MILVUS_DB", "milvus_db")
        milvus_threshold = float(_get("MILVUS_THRESHOLD", "0.54"))
        return cls(
            llm_api_key=llm_key,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            embedding_api_key=embedding_key,
            embedding_base_url=embedding_base_url,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            milvus_url=milvus_url,
            milvus_token=milvus_token,
            milvus_db=milvus_db,
            milvus_threshold=milvus_threshold
        )

    def missing(self):
        """返回缺失的配置项"""
        required = {
            "LLM_API_KEY": self.llm_api_key,
            "LLM_BASE_URL": self.llm_base_url,
            "EMBEDDING_API_KEY": self.embedding_api_key,
            "EMBEDDING_BASE_URL": self.embedding_base_url,
        }
        return [name for name, value in required.items() if not value]

settings = Settings.from_env()