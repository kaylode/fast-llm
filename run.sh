MODEL_NAME=$1

python run_local.py \
    --config-name $MODEL_NAME \
    wandb.mode=offline