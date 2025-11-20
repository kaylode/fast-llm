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

export PATH=$UDOCKER_BIN:$PATH
# export MOUNT_SRC=/home/tnguyenho/spinning-storage/tnguyenho/lsc/long/
# export MOUNT_DST=/sgl-workspace/data/

# Refresh the linker cache
# violently kill the process that is using the port
echo "Killing process using port $LLM_EXPOSE_PORT"
kill -9 $(lsof -t -i:$LLM_EXPOSE_PORT)

# udocker run -p 30000:30000 -v $LLM_CKPT_DIR:/sgl-workspace/llm $CONTAINER_NAME python3 -c "import torch; print(f'TORCH_VERSION={torch.__version__}\nCUDA_AVAILABLE={torch.cuda.is_available()}\nTORCH_CUDA_ARCH_LIST={torch.cuda.get_device_capability()}')"
# udocker run -p $LLM_EXPOSE_PORT:30000 -v $LLM_CKPT_DIR:/sgl-workspace/llm $CONTAINER_NAME python3 -m sglang.launch_server  --model-path /sgl-workspace/llm --host 0.0.0.0 --port 30000 --disable-cuda-graph
# udocker run --user=root $CONTAINER_NAME -p $LLM_EXPOSE_PORT:30000 -v $LLM_CKPT_DIR:/sgl-workspace/llm $CONTAINER_NAME "/sbin/ldconfig && python3 -m sglang.launch_server"  --model-path /sgl-workspace/llm --host 0.0.0.0 --port 30000 
# udocker run -p $LLM_EXPOSE_PORT:30000 -v $LLM_CKPT_DIR:/sgl-workspace/llm $CONTAINER_NAME  python3 -m sglang.launch_server  --model-path /sgl-workspace/llm --host 0.0.0.0 --port 30000 
# chat template https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/conversation.py
# https://github.com/sgl-project/sglang/issues/4645#issuecomment-2743304486 (disable radix cache & chunked prefill size)

# -v $MOUNT_SRC:$MOUNT_DST \
    # --disable-cuda-graph \
# Install vLLM with a specific CUDA version (e.g., 11.8 or 12.6).
# export VLLM_VERSION=$(curl -s https://api.github.com/repos/vllm-project/vllm/releases/latest | jq -r .tag_name | sed 's/^v//')
# export CUDA_VERSION=118 # or 126
# uv pip install https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu${CUDA_VERSION}-cp38-abi3-manylinux1_x86_64.whl --extra-index-url https://download.pytorch.org/whl/cu${CUDA_VERSION}
# pip install 'vllm==0.9.2' --break-system-packages --no-build-isolation &&
# --volume=DIR:DIR map an host file or directory to appear inside the container


rm -rf ~/tmp/nvidia-driver
mkdir -p ~/tmp/nvidia-driver
cp /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* ~/tmp/nvidia-driver/
cp /usr/lib/x86_64-linux-gnu/libcuda.so* ~/tmp/nvidia-driver/

udocker run --user=root -p $LLM_EXPOSE_PORT:30000 \
    -v $LLM_CKPT_DIR:/sgl-workspace/llm \
    -e LANG="en_US.utf-8" \
    -e LC_ALL="en_US.UTF-8" \
    -e LD_LIBRARY_PATH="/usr/lib64-nvidia:/usr/local/nvidia/lib64:/usr/local/nvidia/lib" \
    -e LIBRARY_PATH="/usr/local/cuda/lib64/stubs" \
    -v /home/tnguyenho/tmp/nvidia-driver:/usr/lib64-nvidia \
    --entrypoint /bin/bash $CONTAINER_NAME -c "
    ldconfig /usr/lib64-nvidia && 
    mkdir -p /usr/lib64-nvidia &&
    echo 'Checking NVIDIA devices:' &&
    ls -l /dev/nvidia* &&
    echo 'Checking NVIDIA libraries:' &&
    ls -l /usr/lib64-nvidia/ &&
    nvidia-smi &&
    python3 -c 'import torch; print(torch.cuda.is_available())' &&
    python3 -m sglang.launch_server \
    --model-path /sgl-workspace/llm \
    --host 0.0.0.0 \
    --port 30000 \
    --max-running-requests 4 \
    --disable-overlap-schedule \
    --max-micro-batch-size 1 \
    --num-continuous-decode-steps 4 \
    --max-running-requests 4 \
    --mem-fraction-static 0.9
    "
