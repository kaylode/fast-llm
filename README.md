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
For the judge environment setup, use the provided Makefile commands:
```bash
make build          # Build Docker image
make run            # Run the container
make test           # Build and run
make download-models # Download models
make clean          # Clean up
make zip            # Create submission zip
```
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
