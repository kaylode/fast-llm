.PHONY: help build run download-models clean test zip setup-local test-local engine-info publish

# Load optional env vars from .env (e.g., ENGINE)
-include .env

# Container engine selection: docker or udocker
ENGINE ?= docker
UDOCKER ?= udocker

IMAGE ?= $(DOCKERHUB_USERNAME)/fast-llm:latest
# IMAGE ?= nhtlongcs/fast-llm:latest


help:
	@echo "Available commands:"
	@echo "  make build            - Build the image (docker only)"
	@echo "  make run              - Run the container with $${ENGINE} (docker|udocker)"
	@echo "  make test             - Build (docker) and run"
	@echo "  make download-models  - Download models to local cache"
	@echo "  make create-env       - Setup local venv (requires python3-venv)"
	@echo "  make clean            - Remove images (engine-aware)"
	@echo "  make zip              - Create submission zip file"
	@echo "  make engine-info      - Show selected container engine"
	@echo "  make publish          - Login and push image to Docker Hub (docker only)"
	@echo "\nTips: set ENGINE=udocker to run on clusters without Docker. You can also put ENGINE=udocker in .env"

engine-info:
	@echo "ENGINE=$(ENGINE)"
	@echo "IMAGE=$(IMAGE)"

build:
ifeq ($(ENGINE),docker)
	docker build -t $(IMAGE) .
else
	@echo "Skipping build: ENGINE=$(ENGINE) does not support building from Dockerfile."
	@echo "Options:"
	@echo "  1) Build locally with Docker then export and import into udocker:" \
		  "docker save -o fast-llm.tar $(IMAGE) && $(UDOCKER) load -i fast-llm.tar"
	@echo "  2) Use a prebuilt image available to udocker (udocker pull <image>)."
endif

run:
ifeq ($(ENGINE),docker)
	docker run --rm \
		--memory="128g" \
		--gpus all \
		--network host \
		-v $$(pwd)/.env:/app/src/.env:ro \
		-v $$(pwd)/data:/app/src/data:ro \
		-v $$(pwd)/cache-hf:/app/models:ro \
		-v $$(pwd)/fastllm_evaluation:/app/src/fastllm_evaluation:rw \
		-v $$(pwd)/benchmark.py:/app/src/benchmark.py:rw \
		-v $$(pwd)/inferencePipelineLlamafile:/app/src/inferencePipeline:rw \
		-v $$(pwd)/results:/app/src/results \
		-w /app/src \
		$(IMAGE) /bin/bash -c "python benchmark.py"
else
	$(UDOCKER) run --rm \
		-e DEV=1 \
		-v $$(pwd)/models:/app/models \
		-v $$(pwd)/run.py:/app/run.py \
		-v $$(pwd)/inferencePipeline:/app/inferencePipeline \
		-w /app \
		$(IMAGE) 
# DEBUGLINE: bash -c "echo '📁 /app structure:' && find /app -maxdepth 2 -type f -o -type d"
endif


debug:
ifeq ($(ENGINE),docker)
	docker run --rm -it \
		--memory="128g" \
		--gpus all \
		--network host \
		-v $$(pwd)/.env:/app/src/.env:ro \
		-v $$(pwd)/data:/app/src/data:ro \
		-v $$(pwd)/cache-hf:/app/models:ro \
		-v $$(pwd)/fastllm_evaluation:/app/src/fastllm_evaluation:rw \
		-v $$(pwd)/benchmark.py:/app/src/benchmark.py:rw \
		-v $$(pwd)/inferencePipelineLlamafile:/app/src/inferencePipeline:rw \
		-v $$(pwd)/results:/app/src/results \
		-w /app/src \
		$(IMAGE) /bin/bash -c "python benchmark.py"
else
	taskset -c 0-15 bash -c " ulimit -v $$((128*1024*1024)) && $(UDOCKER) run --rm \
		-e DEV=1 \
		-e LLM_HOST=g128 \
		-e LLM_PORT=30000 \
		-e LLAMA_HOST=127.0.0.1 \
		-e LLAMA_PORT=8081 \
		-e WANDB_API_KEY=$(WANDB_API_KEY) \
		-v $$(pwd)/data:/app/src/data \
		-v $$(pwd)/models:/app/models \
		-v $$(pwd)/benchmark.py:/app/src/benchmark.py \
		-v $$(pwd)/inferencePipelineLlamafile:/app/src/inferencePipeline \
		-v $$(pwd)/run.sh:/app/src/run.sh \
		-v $$(pwd)/results:/app/src/results \
		-w /app \
		$(IMAGE) \
		/bin/bash"
endif

download-models:
	./scripts/download-models.sh

test:
ifeq ($(ENGINE),docker)
	$(MAKE) build IMAGE=$(IMAGE)
endif
	$(MAKE) run ENGINE=$(ENGINE) IMAGE=$(IMAGE)

create-env:
	@echo "Setting up local environment..."
	@if [ ! -d "venv" ]; then \
		python3 -m venv venv; \
		echo "Virtual environment created."; \
	fi
	@echo "Activating venv and installing dependencies..."
	@bash -c "source venv/bin/activate && pip install --upgrade pip && pip install -r inferencePipeline/requirements.txt"
	@echo "Setup complete! Run: source venv/bin/activate"

clean:
ifeq ($(ENGINE),docker)
	docker rmi $(IMAGE) || true
else
	$(UDOCKER) rmi $(IMAGE) || true
endif

zip:
	zip -9 -r submission.zip inferencePipeline/ run.py \
		-x "*/__pycache__/*" "*.pyc" "*.pyo" "*/.cache/*" "*/.pytest_cache/*" "*/venv/*" "*/.venv/*" ".DS_Store"
	@echo "Created submission.zip (excluded cache files)"

# Publish to Docker Hub
# Variables (can be set via environment or .env):
#   DOCKERHUB_USERNAME   - Docker Hub username
#   DOCKERHUB_TOKEN      - Docker Hub access token (preferred) or DOCKERHUB_PASSWORD
#   IMAGE                - Local image (default fast-llm:latest)
#   REMOTE_IMAGE         - Full remote image (e.g. user/fast-llm:tag), optional
#   REMOTE_REPO          - Repo name (default fast-llm), used if REMOTE_IMAGE not provided
#   TAG                  - Tag (default latest)
publish:
ifeq ($(ENGINE),docker)
	@chmod +x scripts/publish-image.sh
	./scripts/publish-image.sh --local-image $(IMAGE) \
		$$( [ -n "$(REMOTE_IMAGE)" ] && echo --remote-image $(REMOTE_IMAGE) ) \
		$$( [ -n "$(DOCKERHUB_USERNAME)" ] && echo --username $(DOCKERHUB_USERNAME) )
else
	@echo "Publish requires Docker CLI. Current ENGINE=$(ENGINE). Please run on a machine with Docker."
endif
