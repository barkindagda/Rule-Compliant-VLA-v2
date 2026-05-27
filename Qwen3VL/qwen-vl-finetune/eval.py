import torch
import sys
import os
import numpy as np
import json
import re
import cv2
import math
import textwrap
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

# Add path to find 'qwenvl' modules
sys.path.append(os.getcwd())

from transformers import AutoProcessor, AutoTokenizer
from qwenvl.model.modeling_qwen3_vla import Qwen3VLA
from peft import PeftModel
from safetensors.torch import load_file as load_safetensors

try:
    from qwenvl.data.rope2d import get_rope_index_3
except ImportError:
    print("❌ Could not import rope2d.")
    sys.exit(1)

# ---------------- CONFIGURATION ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"

# [UPDATE THIS] Your specific checkpoint path
CHECKPOINT = "./checkpoints/vla_action_prediction_v4/checkpoint-1824" 

# [UPDATE THIS] The Cleaned JSON file
DATASET_JSON = "qwenvl/train/data_files/val.json"

# OUTPUTS
OUTPUT_BASE = "./vla_eval_v4"
OUTPUT_IMAGES = os.path.join(OUTPUT_BASE, "frames")
os.makedirs(OUTPUT_IMAGES, exist_ok=True)

# ---------------- HELPER: CHECKPOINT VERIFIER ----------------
def check_checkpoint_integrity(ckpt_path):
    print(f"🔍 Verifying Checkpoint Integrity: {ckpt_path}")
    
    # Check for safetensors or bin
    safe_path = os.path.join(ckpt_path, "adapter_model.safetensors")
    bin_path = os.path.join(ckpt_path, "adapter_model.bin")
    
    loaded_keys = []
    if os.path.exists(safe_path):
        print("   Found .safetensors file.")
        weights = load_safetensors(safe_path)
        loaded_keys = list(weights.keys())
    elif os.path.exists(bin_path):
        print("   Found .bin file.")
        weights = torch.load(bin_path, map_location="cpu")
        loaded_keys = list(weights.keys())
    else:
        print("❌ Error: No model weights found in checkpoint folder!")
        return False

    # Scan for Action Head
    head_found = any("action_head" in k for k in loaded_keys)
    norm_found = any("action_norm" in k for k in loaded_keys)
    
    if not head_found:
        print("\n⚠️  CRITICAL WARNING: 'action_head' weights are MISSING from this checkpoint!")
        print("   This means the model is using a RANDOM UNTRAINED HEAD.")
        print("   -> Prediction values will be garbage (e.g. -1.67, 3.31).")
        print("   -> FIX: You must re-train with '--modules_to_save=action_head,action_norm'.")
        print("   (Proceeding anyway for debugging, but results will be invalid...)\n")
        return False
    else:
        print("✅ Checkpoint contains 'action_head' weights. Integrity OK.")
        return True

# ---------------- HELPER: VISUALIZATION ----------------
def draw_arrow_overlay(cv_img, gt_actions, pred_actions, text_reasoning):
    h, w, _ = cv_img.shape
    center_x, center_y = w // 2, h - 50
    arrow_len = 100
    
    def get_pt(steer):
        # Map -1..1 to angle. Left is negative.
        angle = steer * (math.pi / 2.2) 
        end_x = int(center_x + arrow_len * math.sin(angle))
        end_y = int(center_y - arrow_len * math.cos(angle))
        return (end_x, end_y)

    # Green = Ground Truth
    cv2.arrowedLine(cv_img, (center_x, center_y), get_pt(gt_actions[1]), (0, 255, 0), 4, tipLength=0.2)
    # Red = Predicted
    cv2.arrowedLine(cv_img, (center_x, center_y), get_pt(pred_actions[1]), (0, 0, 255), 3, tipLength=0.2)
    
    # Text Wrapping
    wrapped_lines = textwrap.wrap(text_reasoning, width=100)
    line_height = 25
    header_height = 80 
    padding = 10
    total_box_height = header_height + (len(wrapped_lines) * line_height) + padding

    # Overlay Box
    overlay = cv_img.copy()
    cv2.rectangle(overlay, (0, 0), (w, total_box_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, cv_img, 0.25, 0, cv_img)
    
    # Stats
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(cv_img, f"GT   | Thr: {gt_actions[0]:.2f} | Str: {gt_actions[1]:.2f}", (10, 30), font, 0.7, (0, 255, 0), 2)
    cv2.putText(cv_img, f"PRED | Thr: {pred_actions[0]:.2f} | Str: {pred_actions[1]:.2f}", (10, 65), font, 0.7, (0, 0, 255), 2)
    
    # CoT Text
    y_text = header_height + 10
    for line in wrapped_lines:
        cv2.putText(cv_img, line, (10, y_text), font, 0.5, (230, 230, 230), 1)
        y_text += line_height
    
    return cv_img

# ---------------- HELPER: PLOTTING ----------------
def save_performance_plot(history, output_path):
    plt.switch_backend('Agg') 
    frames = range(len(history["gt_steer"]))
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # Steering
    ax1.plot(frames, history["gt_steer"], label="Ground Truth", color="green", linewidth=2, alpha=0.7)
    ax1.plot(frames, history["pred_steer"], label="Prediction", color="red", linestyle="--", linewidth=2, alpha=0.9)
    ax1.set_ylabel("Steering (-1 to 1)")
    ax1.set_title("Steering Control Evaluation")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Throttle
    ax2.plot(frames, history["gt_throttle"], label="Ground Truth", color="green", linewidth=2, alpha=0.7)
    ax2.plot(frames, history["pred_throttle"], label="Prediction", color="orange", linestyle="--", linewidth=2, alpha=0.9)
    ax2.set_ylabel("Throttle (0 to 1)")
    ax2.set_xlabel("Sample Index")
    ax2.set_title("Throttle Control Evaluation")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"📊 Performance plot saved to {output_path}")

# ---------------- 1. VERIFY CHECKPOINT ----------------
integrity_ok = check_checkpoint_integrity(CHECKPOINT)
if not integrity_ok:
    print("⚠️  Proceeding with evaluation might result in random outputs.")
    # You can uncomment this to force exit:
    # sys.exit(1)

# ---------------- 2. INITIALIZE MODEL ----------------
print(f"🚀 Loading Base Model from {BASE_MODEL}...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
if "<ACT_TOKEN>" not in tokenizer.get_vocab():
    tokenizer.add_special_tokens({"additional_special_tokens": ["<ACT_TOKEN>"]})

# Load Base
base_model = Qwen3VLA.from_pretrained(
    BASE_MODEL, 
    low_cpu_mem_usage=True, 
    torch_dtype=torch.bfloat16
)
base_model.resize_token_embeddings(len(tokenizer))

# Load LoRA + Action Head Weights
print(f"🚀 Loading Adapters & Head from {CHECKPOINT}...")
model = PeftModel.from_pretrained(base_model, CHECKPOINT)
model.to(DEVICE)
model.eval()

processor = AutoProcessor.from_pretrained(BASE_MODEL)

# ---------------- 3. LOAD DATASET ----------------
print(f"📂 Loading JSON Dataset: {DATASET_JSON}")
with open(DATASET_JSON, 'r') as f:
    JSON_DATA = json.load(f)
print(f"📸 Found {len(JSON_DATA)} samples.")

history = {
    "gt_steer": [], "pred_steer": [],
    "gt_throttle": [], "pred_throttle": []
}

# ---------------- 4. MAIN LOOP ----------------
print("🎬 Starting Evaluation...")

for idx, entry in enumerate(tqdm(JSON_DATA)):
    
    # --- A. Setup Image Path ---
    img_path = entry["image"]
    if not os.path.exists(img_path):
        if "/workspace/" in img_path and not os.path.exists("/workspace"):
             img_path = img_path.replace("/workspace/CARLA_Data", "/home/cavlab/Barkin/VLA_project/CARLA_Data")
    
    if not os.path.exists(img_path):
        continue

    # --- B. Get GT & Text ---
    gt_actions = entry.get("action_labels", [0.0, 0.0])
    
    user_text = "Analyze the scene."
    for turn in entry["conversations"]:
        if turn["from"] == "human":
            user_text = re.sub(r'<image>\s*', '', turn["value"]).strip()
            break

    # --- C. Pre-Processing ---
    try:
        pil_image = Image.open(img_path).convert("RGB")
    except:
        continue

    messages = [{"role": "user", "content": [{"type": "image", "image": pil_image}, {"type": "text", "text": user_text}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    inputs = processor(text=[prompt_text], images=[pil_image], padding=True, return_tensors="pt")
    
    merge_size = getattr(processor.image_processor, "merge_size", 2)
    pos_ids, _ = get_rope_index_3(merge_size, inputs["input_ids"], inputs.get("image_grid_thw"), None, None)
    inputs["position_ids"] = pos_ids
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    # --- PHASE 1: GENERATE REASONING (CoT) ---
    curr_input_ids = inputs["input_ids"]
    curr_position_ids = inputs["position_ids"]
    curr_attention_mask = inputs["attention_mask"]
    past_key_values = None
    generated_tokens = []

    # Prefill
    with torch.no_grad():
        outputs = model(
            input_ids=curr_input_ids,
            attention_mask=curr_attention_mask,
            position_ids=curr_position_ids,
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs.get("image_grid_thw"),
            use_cache=True
        )
        past_key_values = outputs.past_key_values
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1).unsqueeze(0)

    # Generation Loop
    for _ in range(120):
        generated_tokens.append(next_token.item())
        curr_input_ids = next_token
        curr_position_ids = curr_position_ids[:, :, -1:] + 1
        curr_attention_mask = torch.cat([curr_attention_mask, torch.ones((1,1), device=DEVICE)], dim=1)
        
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
        past_key_values = outputs.past_key_values
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1).unsqueeze(0)
        
        if next_token.item() == tokenizer.eos_token_id: break

    text_reasoning = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # --- PHASE 2: PREDICT ACTION (DTYPE CORRECTED) ---
    # Trigger the Action Token manually
    action_trigger_ids = tokenizer.encode(" <action> <ACT_TOKEN>", add_special_tokens=False)
    trigger_tensor = torch.tensor([action_trigger_ids], device=DEVICE)
    
    seq_len = trigger_tensor.shape[1]
    curr_position_ids = curr_position_ids[:, :, -1:] + torch.arange(1, seq_len + 1, device=DEVICE).view(1, 1, -1)
    curr_attention_mask = torch.cat([curr_attention_mask, torch.ones((1, seq_len), device=DEVICE)], dim=1)

    with torch.no_grad():
        outputs = model(
            input_ids=trigger_tensor,
            attention_mask=curr_attention_mask,
            position_ids=curr_position_ids,
            past_key_values=past_key_values,
            pixel_values=None,
            image_grid_thw=None,
            output_hidden_states=True,
            use_cache=True
        )
        
        # 1. Get Last Hidden State (<ACT_TOKEN>) and CAST TO FP32
        # FIX: Convert bfloat16 hidden states to float32 to match action head dtype
        last_hidden = outputs.hidden_states[-1][:, -1, :].float()
        
        # 2. Find the correct VLA Module (Handle PEFT)
        # We need the underlying object that holds .action_norm and .action_head
        if hasattr(model, "action_head"): 
            vla_module = model
        elif hasattr(model.base_model, "action_head"):
            vla_module = model.base_model
        elif hasattr(model.base_model, "model") and hasattr(model.base_model.model, "action_head"):
            vla_module = model.base_model.model
        else:
            print("❌ Critical Error: Could not find action_head in model structure!")
            break

        # 3. APPLY FULL HEAD LOGIC MANUALLY
        # [Step A]: Normalize (both tensors now in fp32)
        normed_hidden = vla_module.action_norm(last_hidden)
        
        # [Step B]: Linear Projection (Raw Logits)
        logits = vla_module.action_head(normed_hidden)
        
        # [Step C]: Split Activations (The Fix!)
        # Throttle -> Sigmoid (maps to 0-1)
        pred_throttle = torch.sigmoid(logits[:, 0]).item()
        # Steer -> Tanh (maps to -1 to 1)
        pred_steer = torch.tanh(logits[:, 1]).item()
        
        preds = [pred_throttle, pred_steer]

    # --- STORE & SAVE ---
    history["gt_throttle"].append(gt_actions[0])
    history["gt_steer"].append(gt_actions[1])
    history["pred_throttle"].append(preds[0])
    history["pred_steer"].append(preds[1])

    # Visualization
    cv_img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    vis_img = draw_arrow_overlay(cv_img, gt_actions, preds, text_reasoning)
    
    filename = f"eval_{idx:04d}_{os.path.basename(img_path)}"
    cv2.imwrite(os.path.join(OUTPUT_IMAGES, filename), vis_img)

# ---------------- 5. FINALIZE ----------------
print("💾 Saving final plot...")
plot_path = os.path.join(OUTPUT_BASE, "action_plot.png")
save_performance_plot(history, plot_path)
print("✅ Done!")