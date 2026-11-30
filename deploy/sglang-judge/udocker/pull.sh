#!/bin/bash -l
#SBATCH --job-name=llm         # create a short name for your job
#SBATCH --nodes=1              # node count
#SBATCH --gres=gpu:a100:1      # number of gpus per node
#SBATCH --time=2-00:00:00      # total run time limit (HH:MM:SS)

# Load configuration from .env next to this script
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$script_dir/.env" ]; then
	set -a
	# shellcheck disable=SC1090
	. "$script_dir/.env"
	set +a
else
	echo "Warning: .env not found at $script_dir/.env; using defaults if available" >&2
fi

# Defaults/fallbacks (should match .env defaults)
: "${IMAGE:=lmsysorg/sglang:v0.4.7.post1-cu124}"
: "${CONTAINER_NAME:=gemma3-deploy}"

# Debug: show what values are being used
echo "Using IMAGE: $IMAGE"
echo "Using CONTAINER_NAME: $CONTAINER_NAME"

# Pull image and create container using values from .env
udocker pull "$IMAGE"
echo "Finished pulling image '$IMAGE'"
echo "Creating udocker container '$CONTAINER_NAME' from image '$IMAGE'"
udocker create --name="$CONTAINER_NAME" "$IMAGE"