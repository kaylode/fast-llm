#!/bin/bash

# Download models to local cache before running in offline mode

echo "Downloading models to local cache..."

LOCAL_DIR="./models"
mkdir -p $LOCAL_DIR
# load username and token from .env file
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi
cd $LOCAL_DIR

bash ../scripts/hfd.sh google/gemma-3-270m-it --hf_username $HF_USRNAME --hf_token $HF_TOKEN
bash ../scripts/hfd.sh Qwen/Qwen3-1.7B --hf_username $HF_USRNAME --hf_token $HF_TOKEN
bash ../scripts/hfd.sh Qwen/Qwen3-4B --hf_username $HF_USRNAME --hf_token $HF_TOKEN
bash ../scripts/hfd.sh google/embeddinggemma-300m --hf_username $HF_USRNAME --hf_token $HF_TOKEN
bash ../scripts/hfd.sh google/gemma-3-4b-it --hf_username $HF_USRNAME --hf_token $HF_TOKEN

echo "Models downloaded to $LOCAL_DIR directory"
