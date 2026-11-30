# Round 1: Llamafile on CPU (as submitted: Qwen3-4B Q5_K_M, 2 llamafile servers, Python math tool).
#
#   podman build -f docker/round1-cpu.Dockerfile -t fastllm-round1 .     (or docker build)
#   podman run --rm -v fastllm-cache:/cache -v "$PWD/results:/work/results" \
#       -e FASTLLM_LLAMAFILE_FLAGS="..." fastllm-round1
#
# /cache holds the Hugging Face cache and the exported/quantised GGUF + .llamafile (~13 GB for
# Qwen3-4B), so keep it on a volume. The first run downloads and exports the model; later runs reuse it.
# The container is the intended place to enable the Python math tool (--allow-code-exec in CMD).
FROM docker.io/library/python:3.12-slim

ARG UV_VERSION=0.9.18
ARG TORCH_VERSION=2.14.0

RUN pip install --no-cache-dir "uv==${UV_VERSION}"

ENV PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    FASTLLM_CACHE_DIR=/cache/fastllm \
    HF_HOME=/cache/huggingface \
    LLAMAFILE_HOME=/opt/llamafile-0.9.3 \
    FASTLLM_DATA_DIR=/app/data \
    FASTLLM_LOG_DIR=/work/logs \
    HOME=/work

WORKDIR /app

# Dependencies first (better layer caching): the locked versions, minus torch and its CUDA
# wheels, plus the same torch version from the CPU-only index.
COPY pyproject.toml uv.lock README.md ./
RUN uv venv /opt/venv \
 && uv export --frozen --no-dev --no-hashes --no-emit-project --extra llamafile \
      | grep -v -E '^(torch|nvidia-|triton|cuda-)' > /tmp/requirements.txt \
 && uv pip install --no-cache -r /tmp/requirements.txt \
 && uv pip install --no-cache "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

COPY scripts/download_llamafile.sh scripts/
RUN bash scripts/download_llamafile.sh

COPY src ./src
COPY data ./data
RUN uv pip install --no-cache --no-deps .

# Non-root by default. Rootless podman hosts without subordinate UIDs cannot map another
# UID: build there with --build-arg APP_UID=0.
ARG APP_UID=1000
RUN mkdir -p /cache /work/results /work/logs \
 && if [ "$APP_UID" != "0" ]; then \
      useradd --no-create-home --home-dir /work --uid "$APP_UID" app && chown -R "$APP_UID" /cache /work; \
    fi
USER ${APP_UID}
VOLUME ["/cache", "/work/results"]

ENTRYPOINT ["fastllm"]
CMD ["benchmark", "--pipeline", "round1-llamafile", "--allow-code-exec", "--results-dir", "/work/results"]
