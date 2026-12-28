# 构建 API 和 worker 共用的非特权运行镜像。
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml .
COPY src src
ARG LOCAL_EMBEDDINGS=false
RUN if [ "$LOCAL_EMBEDDINGS" = "true" ]; then pip install --no-cache-dir '.[telemetry,local-embeddings]'; else pip install --no-cache-dir '.[telemetry]'; fi \
    && useradd --create-home --uid 10001 research \
    && mkdir /research-data \
    && chown research:research /research-data
# Compose 为后台进程覆盖启动命令，两个进程使用同一份应用代码。
USER research
EXPOSE 8000
CMD ["uvicorn", "deep_research.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
