MODEL_NAME=$1

python run.py \
    --config-name $MODEL_NAME \
    wandb.mode=offline