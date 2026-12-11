FROM node:22-bookworm-slim AS frontend
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS backend
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock README.md ./
COPY medvision/ medvision/
# Keep the lockfile's application versions, but use official CPU wheels on this VPS.
# The normal PyPI Linux torch wheel otherwise downloads several GB of CUDA libraries.
RUN uv export --frozen --no-dev --no-hashes --no-emit-project > /tmp/locked.txt && \
    grep -vE '^(torch==|torchvision==|triton==|nvidia-|cuda-)' /tmp/locked.txt > /tmp/application.txt && \
    uv venv && \
    uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.0+cpu' 'torchvision==0.29.0+cpu' && \
    uv pip install -r /tmp/application.txt && uv pip install --no-deps -e .
COPY backend/ backend/
COPY configs/ configs/
COPY kg/ kg/
COPY scripts/bootstrap_account.py scripts/bootstrap_account.py
RUN mkdir -p data && useradd --uid 10001 --create-home medvision && chown -R medvision:medvision /app
USER medvision
EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-proxy-headers"]

FROM nginx:stable-alpine AS web
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=frontend /web/dist /usr/share/nginx/html
