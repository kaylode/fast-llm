.PHONY: help build run download-models clean test zip setup-local test-local

help:
	@echo "Available commands:"
	@echo "  make build          - Build the Docker image"
	@echo "  make run            - Run the Docker container"
	@echo "  make download-models- Download models to local cache"
	@echo "  make test           - Build and run the container"
	@echo "  make create-env     - Setup local venv (requires python3-venv)"
	@echo "  make clean          - Remove Docker images and containers"
	@echo "  make zip            - Create submission zip file"

build:
	docker build -t fast-llm:latest .

run:
	docker run --rm \
		--cpus="8" \
		--memory="128g" \
		-e DEV=1 \
		-v $$(pwd)/models:/app/models:ro \
		-v $$(pwd)/run.py:/app/run.py:ro \
		-v $$(pwd)/inferencePipeline:/app/inferencePipeline:ro \
		fast-llm:latest

download-models:
	./scripts/download-models.sh

test: build run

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
	docker rmi fast-llm:latest || true

zip:
	zip -r submission.zip inferencePipeline/ run.py \
		-x "*/__pycache__/*" "*.pyc" "*.pyo" "*/.cache/*" "*/.pytest_cache/*" "*/venv/*" "*/.venv/*" ".DS_Store"
	@echo "Created submission.zip (excluded cache files)"
