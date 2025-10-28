# Fast LLM Inference Pipeline - Docker Setup

This repository contains an inference pipeline that runs in a Docker container matching the challenge specifications.

## Environment Specifications

- **CPU**: AMD x86_64, 16 cores
- **Memory**: 128 GB DDR4
- **OS**: Linux
- **Programming Language**: Python 3.12

## Directory Structure

```
.
├── Dockerfile
└── scripts/
    ├── download-models.sh
    ├── hfd.sh
├── run.py
└── inferencePipeline/
    ├── __init__.py
    ├── load.py
    └── requirements.txt
```

### Using Make (Recommended)
For the judge environment setup, use the provided Makefile commands. You can choose the container engine at runtime:
```bash
# Default uses Docker
make build             # Build image (Docker only)
make run               # Run with selected engine
make test              # Build (Docker) then run
make download-models   # Download models
make clean             # Clean up
make zip               # Create submission zip

# Select engine explicitly
ENGINE=docker make run
ENGINE=udocker make run
```

Note: You can also set `ENGINE=udocker` in a `.env` file to make it the default on your cluster.
### Using local env
For development outside Docker, set up a virtual environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r inferencePipeline/requirements.txt
```

To run locally, please use the following command instead of running python directly, this ensures the offline mode is correctly set:
```bash
bash tests/local_run.sh
```

**Note**: Running the script sets the required environment variables for offline mode to function properly.

```python
def get_model(self):
        model_name = 'google/gemma-3-270m-it'
        if 'MODEL_CACHE_DIR' in os.environ:
            cache_dir = os.environ['MODEL_CACHE_DIR']
        else:
            cache_dir = r'/app/models'
    
        if 'DEV' in os.environ and os.environ['DEV'] == '1':
            model_name = os.path.join(cache_dir, model_name.split('/')[-1])
```

## Important Notes

### Offline Mode
The pipeline is configured to run in **offline mode** (no internet access) as per the challenge requirements:
- `HF_HUB_OFFLINE=1`
- `TRANSFORMERS_OFFLINE=1`

### Model Cache
Models must be pre-downloaded to `/app/models` directory. Use the `download-models.sh` script to download models before running in offline mode.

### Testing Without Models
If you want to test the Docker setup without downloading large models, you can:

1. Modify `inferencePipeline/load.py` to use a smaller model
2. Or run the container with internet access to download models on-the-fly:
   ```bash
    docker run --rm \
       -e HF_HUB_OFFLINE=0 \
       -e TRANSFORMERS_OFFLINE=0 \
       fast-llm:latest
   ```

## Running with udocker (clusters without Docker)

If your cluster only supports udocker, this repository now supports selecting udocker as the container engine.

- Run with udocker:
  ```bash
  ENGINE=udocker make run
  ```

- Build with udocker: udocker cannot build from Dockerfiles. Use one of these options:
  1) Build locally with Docker, then export and import into udocker:
      ```bash
      docker build -t fast-llm:latest .
      docker save -o fast-llm.tar fast-llm:latest
      udocker load -i fast-llm.tar
      ENGINE=udocker make run
      ```
  2) Publish the image to a registry and `udocker pull <image>` on the cluster, then set `IMAGE=<image>`:
      ```bash
      IMAGE=<registry>/<namespace>/fast-llm:latest ENGINE=udocker make run
      ```

What changes when using udocker:
- CPU/memory limits are not enforced (udocker runs in userspace).
- Volume mounts (-v), environment variables (-e), and working directory (-w) are supported and already wired in the Makefile.

## Publishing the image to Docker Hub

You can publish the Docker image using the provided script/Make target. This requires the Docker CLI (not udocker).

If you does not have a Docker Hub account, create one and generate an access token at `https://app.docker.com/accounts/YOUR_USERNAME/settings/personal-access-tokens/create`. Replace `YOUR_USERNAME` with your actual Docker Hub username.

Options:
- Set credentials and variables in `.env`:
    - `DOCKERHUB_USERNAME=<your-username>`
    - `DOCKERHUB_TOKEN=<your-access-token>` (preferred) or `DOCKERHUB_PASSWORD=<your-password>`
    - Optional: `IMAGE=fast-llm:latest`, `REMOTE_IMAGE=<namespace>/fast-llm:<tag>`

- Use the Make target:
    ```bash
    make publish           # pushes IMAGE to REMOTE_IMAGE or to <DOCKERHUB_USERNAME>/fast-llm:latest
    ```

Notes:
- If `REMOTE_IMAGE` is not provided, it will be constructed from `DOCKERHUB_USERNAME` + `REMOTE_REPO` (default `fast-llm`) and `TAG` (default `latest`).
- The publish step logs into Docker Hub using the token/password via stdin for security.


## Creating Submission ZIP

To create the submission zip file:

```bash
zip -r submission.zip inferencePipeline/ run.py
```

Or include everything:

```bash
zip -r submission.zip inferencePipeline/ run.py Dockerfile docker-compose.yml
```

## Pipeline Interface

The `loadPipeline()` function from `inferencePipeline` returns a callable that:
- **Input**: List of questions with format `[{'questionID': int, 'question': str}, ...]`
- **Output**: List of answers with format `[{'questionID': int, 'answer': str}, ...]`

## Troubleshooting

### Local Setup Issues
Activate the virtual environment and ensure all dependencies are installed:
```bash
source venv/bin/activate
pip install -r inferencePipeline/requirements.txt
```

### Out of Memory
If you encounter OOM errors, reduce the model size or adjust memory limits.

### Model Not Found
Ensure models are properly downloaded to the models directory before running in offline mode.

### Permission Issues
Make sure scripts are executable:
```bash
chmod +x docker-build-run.sh download-models.sh
```
