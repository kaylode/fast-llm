# Use Python 3.12 on Linux
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create models directory for local cache
RUN mkdir -p /app/models
RUN mkdir -p /app/src/data
RUN mkdir -p /app/src/results

# Copy the inference pipeline folder and run script
COPY inferencePipeline/ /app/src/inferencePipeline/
COPY pyproject.toml /app/src/pyproject.toml
COPY benchmark.py /app/src/benchmark.py
COPY fastllm_evaluation/ /app/src/fastllm_evaluation/

# Install Python dependencies (use --break-system-packages for Python 3.12+ if needed)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install -e ./src/ && \
    pip install --no-cache-dir -r /app/src/inferencePipeline/requirements.txt

# Set environment variables for offline mode
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV TF_ENABLE_ONEDNN_OPTS=0

# Set the default command
CMD ["python", "/app/src/benchmark.py", "--config-name", "gemma3_4b"]
