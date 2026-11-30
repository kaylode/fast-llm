# Round 2: vLLM on GPU (as submitted: Qwen3-4B Q4_K_M GGUF, fp8 KV cache, prefix caching).
#
#   podman build -f docker/round2-gpu.Dockerfile -t fastllm-round2 .     (or docker build)
#   docker run --rm --gpus all -v fastllm-cache:/cache -v "$PWD/results:/work/results" fastllm-round2
#   podman run --rm --device nvidia.com/gpu=all ...                      (podman + CDI)
#
# Based on the official vLLM image. 0.8.5.post1 (torch 2.6 / CUDA 12.4, NVIDIA driver >= 550) is
# the combination tested end to end; newer vLLM images need a newer driver.
#
# Ampere GPUs (A100, A10, RTX 30xx) have no fp8 E4M3: add -e FASTLLM_KV_CACHE_DTYPE=fp8_e5m2.
# Opt-in post-competition features: -e FASTLLM_ROUTING_MODE=llm, and
# -e FASTLLM_USE_PYTHON_CODE=1 with --allow-code-exec.
ARG VLLM_IMAGE=docker.io/vllm/vllm-openai:v0.8.5.post1
FROM ${VLLM_IMAGE}

# VLLM_USE_V1=0: with vLLM < 0.9 the V1 engine rejects fp8 KV caches, so use V0 (as tested).
ENV PYTHONUNBUFFERED=1 \
    FASTLLM_CACHE_DIR=/cache/fastllm \
    HF_HOME=/cache/huggingface \
    LLAMAFILE_HOME=/opt/llamafile-0.9.3 \
    FASTLLM_DATA_DIR=/app/data \
    FASTLLM_LOG_DIR=/work/logs \
    HOME=/work \
    VLLM_USE_V1=0

WORKDIR /app

# llamafile-quantize builds the Q4_K_M GGUF on first run.
COPY scripts/download_llamafile.sh scripts/
RUN bash scripts/download_llamafile.sh

# Install fastllm's core dependencies into the image's Python, leaving vLLM's torch and
# transformers untouched (fastllm's vllm extra is satisfied by the base image).
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN python3 -m pip install --no-cache-dir . \
 && python3 -c "import vllm, transformers, fastllm; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"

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
CMD ["benchmark", "--pipeline", "round2-vllm", "--results-dir", "/work/results"]
