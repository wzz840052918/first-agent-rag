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
app/
  agent/        # 手写 ReAct 与 LangGraph Agent
  api/          # FastAPI 后端
  core/         # 模型与 Milvus 客户端工厂
  retrieval/    # 混合检索（BM25 + RRF）
  scripts/      # 入库、评估等脚本
frontend/       # Streamlit 前端
eval/           # 评估集与结果
Dockerfile
docker-compose.yml
```

## 安全说明

- 密钥只放在本地 `.env`，不进 Git、不进镜像（`.dockerignore` 已排除）
- 容器以非 root 用户运行；会话数据存于 Docker 数据卷
