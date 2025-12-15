import torch
import json
import os
import shutil
from tqdm import tqdm
from transformers import AutoProcessor, AutoConfig
from peft import PeftModel

# ======================= CONFIGURATION =======================
# 1. MODEL DETAILS
# We use the base Qwen2 weights, but load them into our Custom VLA Architecture
BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
DATASET_PATH = "qwen_vla_dataset.json"

# 2. CHECKPOINT SEARCH
# Automatically finds the latest checkpoint in your output directory
CHECKPOINT_ROOT = "./checkpoints/vla_pilot_run"

# =============================================================

def get_latest_checkpoint(root_dir):
    if not os.path.exists(root_dir):
        print(f"⚠️ Checkpoint directory {root_dir} not found.")
        return None
    
    subfolders = [f.path for f in os.scandir(root_dir) if f.is_dir() and "checkpoint" in f.name]
    if not subfolders:
        print("⚠️ No checkpoints found.")
        return None
        
    latest = max(subfolders, key=os.path.getmtime)
    print(f"🔄 Found latest checkpoint: {latest}")
    return latest

def load_vla_model(base_model_id, adapter_dir):
    print(f"🚀 Loading Custom VLA Architecture (Qwen3VLA) using weights from {base_model_id}...")
    
    # [CRITICAL STEP 1] Import the Custom Class
    try:
        from modeling_qwen3_vla import Qwen3VLA
    except ImportError:
        print("❌ Error: modeling_qwen3_vla.py not found. Make sure it is in this folder.")
        exit(1)

    # [CRITICAL STEP 2] Load Config & Model
    # We load the config first to ensure the model initializes correctly
    config = AutoConfig.from_pretrained(base_model_id)
    
    # Instantiate the VLA model
    # Note: This will warn about 'unexpected keys' for action_head. This is NORMAL (we trained them via LoRA/Head)
    model = Qwen3VLA.from_pretrained(
        base_model_id,
        config=config,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )

    # [CRITICAL STEP 3] Resize for Special Tokens
    # We must add <ACT_TOKEN> exactly as we did during training
    processor = AutoProcessor.from_pretrained(base_model_id)
    if "<ACT_TOKEN>" not in processor.tokenizer.get_vocab():
        print("➕ Adding <ACT_TOKEN> to tokenizer...")
        processor.tokenizer.add_special_tokens({"additional_special_tokens": ["<ACT_TOKEN>"]})
        model.resize_token_embeddings(len(processor.tokenizer))
    
    # [CRITICAL STEP 4] Load Trained Weights (LoRA + Action Head)
    if adapter_dir:
        print(f"🔗 Loading Adapters from {adapter_dir}...")
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload() # Merge for faster inference

    return model, processor

def evaluate():
    # 1. Setup
    adapter_dir = get_latest_checkpoint(CHECKPOINT_ROOT)
    model, processor = load_vla_model(BASE_MODEL_ID, adapter_dir)
    model.eval()
    
    # 2. Load Data
    # Handle Docker vs Host paths if necessary
    if not os.path.exists(DATASET_PATH):
        # Fallback if we are in docker but using host json name
        if os.path.exists("qwen_vla_dataset_docker.json"):
             DATASET_PATH_USE = "qwen_vla_dataset_docker.json"
        else:
             print("❌ Dataset not found.")
             return
    else:
        DATASET_PATH_USE = DATASET_PATH

    print(f"📂 Loading validation data from {DATASET_PATH_USE}...")
    with open(DATASET_PATH_USE, 'r') as f:
        data = json.load(f)
    
    # 3. Evaluation Loop
    results = []
    print(f"\n📊 Running Inference on first 10 samples...")
    
    for i, entry in enumerate(data[:10]):
        image_path = entry['image']
        
        # Verify image exists
        if not os.path.exists(image_path):
            print(f"⚠️ Image missing: {image_path}, skipping.")
            continue

        # Prepare Prompt
        prompt = entry['conversations'][0]['value']
        text_prompt = prompt.replace("<image>", "").strip()
        
        # Construct Messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": text_prompt},
                ],
            }
        ]
        
        # Preprocess Inputs
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # [CRITICAL] Append the trigger for the action head
        text_input += " <action> <ACT_TOKEN>"
        
        inputs = processor(
            text=[text_input],
            images=[image_path],
            padding=True,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            # --- A. PREDICT ACTIONS (Steering/Throttle) ---
            # We run a forward pass to get hidden states
            outputs = model(**inputs, output_hidden_states=True)
            
            # Extract the hidden state of the LAST token (<ACT_TOKEN>)
            # Shape: [1, seq_len, hidden_size] -> [1, hidden_size]
            last_hidden_state = outputs.hidden_states[-1][:, -1, :]
            
            # Pass through our custom Action Head
            action_preds = model.action_head(last_hidden_state) # [1, 2]
            
            throttle_pred = action_preds[0, 0].item()
            steer_pred = action_preds[0, 1].item()
            
            # --- B. PREDICT REASONING (Text) ---
            # Generate text response following the action
            generated_ids = model.generate(
                **inputs, 
                max_new_tokens=128,
                do_sample=False # Deterministic
            )
            
            # Decode only the new text
            input_len = inputs.input_ids.shape[1]
            generated_text = processor.batch_decode(
                generated_ids[:, input_len:], 
                skip_special_tokens=True
            )[0]

        # Get Ground Truth
        gt_throttle, gt_steer = entry.get('action_labels', [0.0, 0.0])

        # Print Result
        print("-" * 50)
        print(f"Sample {i+1} | Intent: {text_prompt.split('Cmd:')[1].split('.')[0] if 'Cmd:' in text_prompt else 'N/A'}")
        print(f"  🎯 TARGET: Thr={gt_throttle:.4f}, Str={gt_steer:.4f}")
        print(f"  🤖 MODEL : Thr={throttle_pred:.4f}, Str={steer_pred:.4f}")
        print(f"  📝 REASON: {generated_text.strip()[:100]}...")

        results.append({
            "image": image_path,
            "prediction": [throttle_pred, steer_pred],
            "ground_truth": [gt_throttle, gt_steer],
            "reasoning": generated_text
        })

    # Save Results
    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Saved results to eval_results.json")

if __name__ == "__main__":
    evaluate()