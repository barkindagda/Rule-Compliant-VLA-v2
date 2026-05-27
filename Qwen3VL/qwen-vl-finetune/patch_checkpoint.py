import os
import json
from transformers import AutoProcessor

MODEL_PATH = "Qwen/Qwen2.5-VL-7B-Instruct" # Or the specific 2B base variation you used
CHECKPOINT_DIR = "/workspace/Qwen3VL/qwen-vl-finetune/checkpoints/vla_action_prediction_v6/checkpoint-1100"

print(f"🔄 Fetching pristine processor configurations from {MODEL_PATH}...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)

print(f"💾 Stitching missing processor elements into SFT Checkpoint: {CHECKPOINT_DIR}")
processor.save_pretrained(CHECKPOINT_DIR)

# Let's fix any tokenizer configuration fallbacks by ensuring processor_config exists
processor_config_file = os.path.join(CHECKPOINT_DIR, "processor_config.json")
if not os.path.exists(processor_config_file):
    config_payload = {
        "processor_class": "Qwen2_5_VLProcessor",
        "image_processor": "Qwen2_5_VLImageProcessor",
        "tokenizer": ["Qwen2TokenizerFast", "Qwen2Tokenizer"]
    }
    with open(processor_config_file, "w") as f:
        json.dump(config_payload, f, indent=2)

print("✅ Checkpoint fully synchronized! You can now load it standalone.")