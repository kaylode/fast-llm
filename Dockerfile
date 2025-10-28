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

# Copy the inference pipeline folder and run script
COPY inferencePipeline/ /app/inferencePipeline/
COPY run.py /app/run.py

# Install Python dependencies (use --break-system-packages for Python 3.12+ if needed)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/inferencePipeline/requirements.txt

# Set environment variables for offline mode
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV TF_ENABLE_ONEDNN_OPTS=0

# Set the default command
CMD ["python", "run.py"]
