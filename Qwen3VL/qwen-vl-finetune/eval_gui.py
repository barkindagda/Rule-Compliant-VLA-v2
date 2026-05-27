import torch
import sys
import os
import numpy as np
import json
import re

# Add path to find 'qwenvl' modules
sys.path.append(os.getcwd())

from transformers import AutoProcessor, AutoTokenizer
from qwenvl.model.modeling_qwen3_vla import Qwen3VLA
from peft import PeftModel
from PIL import Image

try:
    from qwenvl.data.rope2d import get_rope_index_3
except ImportError:
    print("❌ Could not import rope2d.")
    sys.exit(1)

# ---------------- CONFIGURATION ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
CHECKPOINT = "./checkpoints/vla_action_prediction/checkpoint-2960" 

# Target Data
DATASET_JSON = "qwenvl/train/data_files/qwen_vla_dataset_docker.json"
# The image you want to test (must exist in the JSON)
IMAGE_PATH = "/workspace/CARLA_Data/collected_data/Town03/2025_11_22_23_18_28/images/000003.png"

# ---------------- HELPER: DYNAMIC DATA LOADER ----------------
def load_sample_data(image_path, json_path):
    print(f"🔍 Searching for image in {json_path}...")
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
            
        found_entry = None
        for entry in data:
            # Check for exact match or filename match
            if entry["image"].strip() == image_path.strip() or \
               os.path.basename(entry["image"]) == os.path.basename(image_path):
                found_entry = entry
                break
        
        if not found_entry:
            print(f"❌ Image '{image_path}' not found in dataset!")
            sys.exit(1)
            
        # 1. Get Ground Truth Actions
        gt_actions = found_entry.get("action_labels", [0.0, 0.0])
        
        # 2. Get User Prompt text
        # We look for the "human" turn and strip the <image> tag to get raw text
        user_text = ""
        for turn in found_entry["conversations"]:
            if turn["from"] == "human":
                raw_text = turn["value"]
                # Remove <image> tags (we add them back via processor later)
                user_text = re.sub(r'<image>\s*', '', raw_text).strip()
                break
                
        return gt_actions, user_text

    except FileNotFoundError:
        print(f"❌ Dataset file {json_path} not found.")
        sys.exit(1)

# --- LOAD DATA DYNAMICALLY ---
gt_actions, dynamic_user_text = load_sample_data(IMAGE_PATH, DATASET_JSON)
gt_throttle, gt_steering = gt_actions[0], gt_actions[1]

print(f"✅ Data Loaded:")
print(f"   GT Action: [{gt_throttle}, {gt_steering}]")
print(f"   User Prompt: {dynamic_user_text[:50]}...") # Print first 50 chars

# ---------------- 1. LOAD MODEL ----------------
print(f"🚀 Loading VLA Model from {CHECKPOINT}...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
if "<ACT_TOKEN>" not in tokenizer.get_vocab():
    tokenizer.add_special_tokens({"additional_special_tokens": ["<ACT_TOKEN>"]})

base_model = Qwen3VLA.from_pretrained(
    BASE_MODEL, 
    low_cpu_mem_usage=True, 
    torch_dtype=torch.bfloat16
)
base_model.resize_token_embeddings(len(tokenizer))

model = PeftModel.from_pretrained(base_model, CHECKPOINT)
model.to(DEVICE)
model.eval()

processor = AutoProcessor.from_pretrained(BASE_MODEL)

# ---------------- 2. PREPARE INPUTS ----------------
image = Image.open(IMAGE_PATH).convert("RGB")

messages = [
    {
        "role": "user", 
        "content": [
            {"type": "image", "image": image}, 
            {"type": "text", "text": dynamic_user_text} # <--- USING DYNAMIC TEXT
        ]
    }
]

prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
prompt_text += "<action> <ACT_TOKEN>"

inputs = processor(
    text=[prompt_text],
    images=[image],
    padding=True,
    return_tensors="pt",
)

# Calculate 3D Position IDs
merge_size = getattr(processor.image_processor, "merge_size", 2)
position_ids, _ = get_rope_index_3(
    merge_size,
    inputs["input_ids"],
    image_grid_thw=inputs.get("image_grid_thw", None),
    video_grid_thw=inputs.get("video_grid_thw", None),
    second_per_grid_ts=None
)
inputs["position_ids"] = position_ids
inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

# ---------------- 3. PHASE 1: PREFILL & ACTION PREDICTION ----------------
print("\n🚗 Phase 1: Prefill & Action Prediction...")

throttle_pred = 0.0
steering_pred = 0.0

with torch.no_grad():
    outputs = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        position_ids=inputs["position_ids"],
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs.get("image_grid_thw"),
        use_cache=True,
        output_hidden_states=True 
    )

    # --- EXTRACT ACTIONS ---
    last_layer_features = outputs.hidden_states[-1] 
    last_token_feature = last_layer_features[:, -1, :]

    if hasattr(model, "base_model") and hasattr(model.base_model, "action_head"):
        action_head = model.base_model.action_head
    elif hasattr(model.base_model, "model") and hasattr(model.base_model.model, "action_head"):
        action_head = model.base_model.model.action_head
    else:
        action_head = model.action_head

    action_values = action_head(last_token_feature).float().cpu().numpy()[0]
    throttle_pred = action_values[0]
    steering_pred = action_values[1]
    
    # --- PREPARE FOR GENERATION ---
    past_key_values = outputs.past_key_values
    next_token_logits = outputs.logits[:, -1, :]
    next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)


# ---------------- 4. PHASE 2: TEXT GENERATION LOOP ----------------
print("🧠 Phase 2: Generating Text...")

generated_tokens = [next_token.item()]
curr_input_ids = next_token
curr_position_ids = inputs["position_ids"][:, :, -1:] + 1 
curr_attention_mask = torch.cat([inputs["attention_mask"], torch.ones((1,1), device=DEVICE)], dim=1)

for _ in range(256):
    with torch.no_grad():
        outputs = model(
            input_ids=curr_input_ids,
            attention_mask=curr_attention_mask,
            position_ids=curr_position_ids,
            past_key_values=past_key_values,
            pixel_values=None,      
            image_grid_thw=None,    
            use_cache=True
        )

    next_token_logits = outputs.logits[:, -1, :]
    next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
    
    if next_token.item() == tokenizer.eos_token_id:
        break
        
    generated_tokens.append(next_token.item())
    
    curr_input_ids = next_token
    curr_position_ids = curr_position_ids + 1
    curr_attention_mask = torch.cat([curr_attention_mask, torch.ones((1,1), device=DEVICE)], dim=1)
    past_key_values = outputs.past_key_values

text_output = tokenizer.decode(generated_tokens, skip_special_tokens=True)

# ---------------- 5. FINAL REPORT ----------------
print("\n" + "="*65)
print("🤖 VLA EVALUATION REPORT (DYNAMIC DATA)")
print("="*65)
print(f"{'METRIC':<15} | {'PREDICTED':<12} | {'GROUND TRUTH':<12} | {'ERROR':<12}")
print("-" * 65)
print(f"{'Throttle':<15} | {throttle_pred:<12.4f} | {gt_throttle:<12.4f} | {abs(throttle_pred - gt_throttle):<12.4f}")
print(f"{'Steering':<15} | {steering_pred:<12.4f} | {gt_steering:<12.4f} | {abs(steering_pred - gt_steering):<12.4f}")
print("-" * 65)
print(f"► USER PROMPT:\n{dynamic_user_text[:100]}...")
print("-" * 65)
print(f"► REASONING OUTPUT:\n{text_output}")
print("="*65)