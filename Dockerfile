# =========================================================
# AI Travel Agent — container image for Google Cloud Run
# =========================================================
FROM python:3.13-slim

# PYTHONUNBUFFERED: print() output shows up in Cloud Run logs immediately.
# UV_*: where uv keeps the pre-downloaded AviationStack MCP server, and
#       never download a separate Python (the image already has 3.13).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_PYTHON_DOWNLOADS=never \
    PORT=8080

WORKDIR /app

# 1) Dependencies first: this layer is cached and only rebuilt when
#    requirements.txt changes, so code-only changes build fast.
COPY requirements.txt .
RUN pip install -r requirements.txt uv==0.13.13

# 2) Pre-download the pinned AviationStack MCP server, so a running app
#    never downloads code. (Only used when AVIATIONSTACK_AIRPORT_SEARCH=true.)
RUN uvx --from aviationstack-mcp==1.8.1 python -c "import aviationstack_mcp"

# 3) The app itself (.dockerignore keeps .env, venv/ etc. out of the image)
COPY . .

# 4) Run as a normal user, not root
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app /opt/uv-cache
USER appuser

EXPOSE 8080

# Cloud Run tells the app which port to use through $PORT.
# 0.0.0.0 = accept connections from outside the container.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-keep-alive 75"]
