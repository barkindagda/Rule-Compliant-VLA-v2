#!/bin/bash

echo "⚙️  Setting up VLA Environment..."

# 1. Core Training Libraries
echo "📦 Installing DeepSpeed & PEFT..."
pip install deepspeed peft accelerate bitsandbytes

# 2. Optimization (Critical for Qwen)
echo "⚡ Installing Flash Attention 2 (This might take a few minutes)..."
# We use --no-build-isolation to speed up compilation
pip install flash-attn --no-build-isolation

# 3. Logging & Utilities
echo "📊 Installing WandB & Utilities..."
pip install wandb matplotlib tensorboard

# 4. Fix potential Protobuf/Transformers version issues
pip install "transformers>=4.37.0" "protobuf>=3.20"

echo "✅ Environment Ready! You can now run training."
