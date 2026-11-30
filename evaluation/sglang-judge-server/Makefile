# Makefile with ENGINE switch (udocker|docker)
# Usage examples:
#   make pull ENGINE=udocker
#   make serve ENGINE=docker

SHELL := /bin/bash
.DEFAULT_GOAL := help

# Engine selection (udocker|docker)
ENGINE ?= udocker

# Locations
ENV_FILE ?= udocker/.env
COMPOSE_FILE := docker/docker-compose.yml
DOCKER_COMPOSE := docker compose -f $(COMPOSE_FILE) --env-file $(ENV_FILE)

# Load .env values for Make and export to child processes
# This allows both docker compose and shell targets to reuse the same config
ifneq (,$(wildcard $(ENV_FILE)))
include $(ENV_FILE)
export IMAGE CONTAINER_NAME LLM_CKPT_DIR LLM_EXPOSE_PORT UDOCKER_BIN MOUNT_SRC MOUNT_DST
endif

# If UDOCKER_BIN is provided in .env, prepend it to PATH for child processes
ifdef UDOCKER_BIN
export PATH := $(UDOCKER_BIN):$(PATH)
endif

# Validate ENGINE option
ifeq ($(ENGINE),udocker)
ENGINE_NAME := udocker
else ifeq ($(ENGINE),docker)
ENGINE_NAME := docker
else
$(error Unsupported ENGINE '$(ENGINE)'. Use ENGINE=udocker or ENGINE=docker)
endif

.PHONY: help env pull create grant serve stop logs status clean compose-up compose-down

help:
	@echo "Targets (ENGINE=$(ENGINE_NAME))"
	@echo "  pull         - Pull image (and create container for udocker)"
	@echo "  create       - Create container (udocker: with pull.sh; docker: compose create)"
	@echo "  grant        - Setup NVIDIA (udocker only; docker: no-op)"
	@echo "  serve        - Run service (udocker: foreground; docker: compose up -d)"
	@echo "  stop         - Stop service (udocker: kill port; docker: compose down)"
	@echo "  logs         - Tail logs (docker only)"
	@echo "  status       - Show status"
	@echo "  clean        - Remove containers (docker: down -v; udocker: rm)"
	@echo ""
	@echo "Variables: ENGINE=udocker|docker (default udocker), ENV_FILE=$(ENV_FILE)"

env:
	@echo "ENGINE=$(ENGINE_NAME)"
	@echo "IMAGE=$(IMAGE)"
	@echo "CONTAINER_NAME=$(CONTAINER_NAME)"
	@echo "LLM_CKPT_DIR=$(LLM_CKPT_DIR)"
	@echo "LLM_EXPOSE_PORT=$(LLM_EXPOSE_PORT)"
	@echo "UDOCKER_BIN=$(UDOCKER_BIN)"

# Pull
pull:
ifeq ($(ENGINE_NAME),udocker)
	bash udocker/pull.sh
else
	$(DOCKER_COMPOSE) pull
endif

# Create
create:
ifeq ($(ENGINE_NAME),udocker)
	bash udocker/pull.sh
else
	$(DOCKER_COMPOSE) create
endif

# Grant NVIDIA permissions/setup
grant:
ifeq ($(ENGINE_NAME),udocker)
	bash udocker/grant.sh
else
	@echo "[docker] grant: no-op (handled by runtime)"
endif

# Serve
serve:
ifeq ($(ENGINE_NAME),udocker)
	bash udocker/serve.sh
else
	$(DOCKER_COMPOSE) up 
endif

# Stop
stop:
ifeq ($(ENGINE_NAME),udocker)
	@if command -v lsof >/dev/null 2>&1; then \
	  PID_TO_KILL="$$(lsof -t -i:$(LLM_EXPOSE_PORT) 2>/dev/null || true)"; \
	  if [ -n "$$PID_TO_KILL" ]; then \
	    echo "Killing processes on port $(LLM_EXPOSE_PORT): $$PID_TO_KILL"; \
	    kill -9 $$PID_TO_KILL || true; \
	  else \
	    echo "No process found on port $(LLM_EXPOSE_PORT)"; \
	  fi; \
	else \
	  echo "lsof not found; cannot auto-kill port $(LLM_EXPOSE_PORT)"; \
	fi
else
	$(DOCKER_COMPOSE) down
endif

# Logs
logs:
ifeq ($(ENGINE_NAME),udocker)
	@echo "[udocker] logs: serve.sh runs in foreground; no separate logs command."
else
	$(DOCKER_COMPOSE) logs -f
endif

# Status
status:
ifeq ($(ENGINE_NAME),udocker)
	@echo "Port $(LLM_EXPOSE_PORT) usage:"; \
	if command -v lsof >/dev/null 2>&1; then lsof -i :$(LLM_EXPOSE_PORT) || true; else echo "lsof not installed"; fi; \
	echo "Processes for sglang.launch_server:"; ps aux | grep sglang.launch_server | grep -v grep || true
else
	docker ps --filter name=$(CONTAINER_NAME)
endif

# Clean containers
clean:
ifeq ($(ENGINE_NAME),udocker)
	-udocker rm --force $(CONTAINER_NAME)
else
	$(DOCKER_COMPOSE) down -v
endif
