# 企业知识库智能问答 Agent

基于 LangChain + LangGraph + Milvus 从 0 构建的企业知识库智能问答 Agent：支持文档上传入库、带出处的检索问答、多轮记忆与工具调用，前后端分离，Docker Compose 一键部署。

## 功能

- **文档入库**：上传 txt/md，结构切分 + 长块递归二次切分，bge-m3 向量化后写入 Milvus；先删后入，重复入库幂等
- **检索问答**：向量检索 Top-K + 相似度阈值过滤 + 生成约束三层防线，回答标注出处，文档外问题拒答
- **Agent 工具路由**：知识问题调知识库检索、算术调计算器、闲聊直接回答；先手写 ReAct 循环，再用 LangGraph 重构
- **多轮记忆**：Checkpointer + Thread ID 会话隔离，SQLite 持久化，重启不丢
- **混合检索（可开关）**：向量 + BM25（jieba 分词）RRF 融合，环境变量 `RETRIEVAL=hybrid` 启用

## 技术栈

Python 3.12 · LangChain · LangGraph · Milvus（HNSW + COSINE）· BAAI/bge-m3（1024 维）· FastAPI · SQLite · Streamlit · Docker Compose

依赖以 `包名==版本号` 精确钉版维护，见 `requirements.txt`。

## 快速开始

### Docker 部署（推荐）

```bash
# 1. 配置环境变量（复制 .env.example 为 .env 并填入自己的密钥与 Milvus 地址）
# 2. 构建并启动
docker compose up -d --build
```

- 前端：http://localhost:8501
- 后端接口文档：http://localhost:8000/docs

### 本地运行

```bash
pip install -r requirements.txt
uvicorn app.api.main:app --port 8000        # 终端 1：后端
streamlit run frontend/app.py               # 终端 2：前端
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| POST | `/chat` | 对话（`message` + `thread_id`） |
| POST | `/upload` | 上传 txt/md 文档并入库 |

## 检索评估

自建 17 题评估集（文档内 / 换说法 / 精确术语 / 文档外拒答），脚本 `app/scripts/eval_retrieval.py` 输出 Hit@4、MRR 与阈值扫描：

| 模式 | Hit@4 | MRR | 阈值 0.54 决策准确率 |
| --- | --- | --- | --- |
| 纯向量 | 1.0 | 0.962 | 1.0 |
| 向量 + BM25 混合 | 1.0 | 0.962 | 1.0 |

相似度阈值 0.54 由阈值扫描得出：该答题最低 Top-1 相似度 0.558、该拒题最高 0.515，取区间中点留双侧间隔裕度。当前 147 块数据规模下混合检索无可测增益，保留为可开关方案，数据量增长后启用。

## 项目结构

```
first-agent-rag/
├── app/
│   ├── __init__.py
│   ├── agent/                  # Agent 实现
│   │   ├── __init__.py
│   │   ├── react_agent.py      # 手写 ReAct 循环、工具定义与系统提示词
│   │   └── graph_agent.py      # LangGraph 状态图 Agent（工具路由、历史裁剪、会话持久化）
│   ├── api/                    # FastAPI 后端
│   │   ├── __init__.py
│   │   └── main.py             # 接口：/health、/chat、/upload；SQLite Checkpointer
│   ├── core/                   # 核心配置与客户端
│   │   ├── __init__.py
│   │   ├── config.py           # 读取 .env，封装 Settings
│   │   ├── models.py           # LLM 与 Embedding 模型工厂
│   │   └── milvus_client.py    # Milvus 客户端，自动初始化数据库和集合
│   ├── scripts/                # 命令行脚本
│   │   ├── __init__.py
│   │   ├── ingest.py           # 文档切分、向量化、幂等入库
│   │   ├── ask.py              # 检索问答 CLI（阈值过滤、出处标注、拒答）
│   │   ├── create_collection.py# 重建 knowledge_base 集合
│   │   ├── inventory.py        # 统计集合中各来源的文本块数量
│   │   ├── eval_retrieval.py   # 检索评估：Hit@4、MRR、阈值扫描
│   │   └── smoke_test.py       # 配置、LLM、Embedding 冒烟测试
│   ├── eval/                   # 检索评估
│   │   ├── __init__.py
│   │   ├── hybrid.py           # 混合检索：向量 + BM25 + RRF
│   │   ├── eval_set.jsonl      # 评估题集
│   │   └── results.json        # 评估结果明细
│   └── frontend/               # Streamlit 前端
│       ├── __init__.py
│       └── app.py              # 聊天界面、会话切换、文档上传
├── .env.example                # 环境变量模板
├── .gitignore
├── .dockerignore
├── Dockerfile                  # 前后端共用镜像
├── docker-compose.yml          # api 与 frontend 服务编排
├── requirements.txt            # Python 依赖（精确版本）
└── README.md
```

## 安全说明

- 密钥只放在本地 `.env`，不进 Git、不进镜像（`.dockerignore` 已排除）
- 容器以非 root 用户运行；会话数据存于 Docker 数据卷
