#!/bin/bash
set -e

echo "⚙️ Setting up Qwen3-VLA Environment..."

# Optional but strongly recommended inside Docker
export PIP_NO_CACHE_DIR=1

# ------------------------------------------------------------------
# 1. Remove incompatible old versions
# ------------------------------------------------------------------
echo "🧹 Cleaning old installs..."
pip uninstall -y transformers peft mistral-common tokenizers || true

# ------------------------------------------------------------------
# 2. Core dependencies
# ------------------------------------------------------------------
echo "📦 Installing training dependencies..."
pip install \
    deepspeed \
    accelerate \
    bitsandbytes \
    wandb \
    matplotlib \
    tensorboard \
    "protobuf>=3.20"

# ------------------------------------------------------------------
# 3. Qwen3-VL compatible Transformers stack
# PyPI wheels were missing qwen3_vl
# ------------------------------------------------------------------
echo "🤗 Installing latest Transformers..."
pip install git+https://github.com/huggingface/transformers.git

echo "🔧 Installing latest PEFT..."
pip install git+https://github.com/huggingface/peft.git

echo "🧠 Installing mistral-common..."
pip install -U mistral-common

# ------------------------------------------------------------------
# 4. Flash Attention 2
# ------------------------------------------------------------------
echo "⚡ Installing Flash Attention 2..."
pip install flash-attn --no-build-isolation

# ------------------------------------------------------------------
# 5. Verify imports before training
# ------------------------------------------------------------------
echo "🧪 Verifying environment..."

python -c "
import transformers, peft, mistral_common

print('transformers:', transformers.__version__)
print('peft:', peft.__version__)
print('mistral-common:', mistral_common.__version__)

assert hasattr(transformers, 'HybridCache')

from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from mistral_common.protocol.instruct.request import ReasoningEffort

print('✅ Qwen3-VL stack verified')
"

echo "✅ Environment Ready! You can now run training."