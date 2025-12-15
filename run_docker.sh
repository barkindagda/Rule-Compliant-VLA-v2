#!/bin/bash

# Configuration
IMAGE_NAME="qwen3-vla"
PROJECT_ROOT=$(pwd) 
CACHE_DIR="$HOME/.cache/huggingface"
# [CRITICAL] Set the working directory path inside the container
WORK_DIR="/workspace/Qwen3VL/qwen-vl-finetune"

echo "🚀 Starting VLA Docker Environment with GUI Support..."

# Allow X11 connections (Critical for GUI)
xhost +local:docker

sudo docker run --gpus all -it --rm \
    --ipc=host \
    --shm-size=16g \
    --name vla_training_container \
    -v "$PROJECT_ROOT":/workspace \
    -v "$CACHE_DIR":/root/.cache/huggingface \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -e DISPLAY=$DISPLAY \
    -w "$WORK_DIR" \
    $IMAGE_NAME \
    bash