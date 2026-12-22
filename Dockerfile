# 企业知识库智能问答 Agent - 后端/前端共用镜像
FROM python:3.12-slim

WORKDIR /app

# 先装依赖（利用层缓存：requirements 不变时不重装）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再拷代码
COPY app ./app
COPY frontend ./frontend

# 非 root 运行
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
# 默认启动后端；前端服务在 compose 里覆盖 command
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
