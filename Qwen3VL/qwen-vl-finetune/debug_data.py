import sys
import os
import json
import torch
from transformers import AutoProcessor, AutoTokenizer

# Add local path to find qwenvl modules
sys.path.append(os.getcwd())

try:
    from qwenvl.data.data_processor import preprocess_qwen_visual
except ImportError:
    print("❌ Error: Run this from the 'qwen-vl-finetune' folder.")
    sys.exit(1)

# CONFIG
MODEL_PATH = "Qwen/Qwen3-VL-2B-Instruct"
DATA_PATH = "qwen_vla_dataset.json"

def main():
    print(f"🕵️  Forensic Data Inspection for {MODEL_PATH}...")
    
    # 1. Load Processor
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    # Add ACT token just like in training
    if "<ACT_TOKEN>" not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({'additional_special_tokens': ["<ACT_TOKEN>"]})
    
    # 2. Load Raw Data
    if not os.path.exists(DATA_PATH):
        print(f"❌ Dataset not found at {DATA_PATH}")
        return

    with open(DATA_PATH, "r") as f:
        data = json.load(f)
    
    # Pick the first sample
    sample = data[0]
    print(f"\n📸 Image: {sample.get('image', 'No Image')}")
    
    # 3. Run the Exact Training Preprocessor
    # We wrap it in a list because the processor expects a batch
    data_dict = preprocess_qwen_visual([sample], processor)
    
    input_ids = data_dict["input_ids"][0]
    labels = data_dict["labels"][0]
    
    print(f"📊 Sequence Length: {len(input_ids)}")
    
    # 4. VISUALIZE THE MASKS
    print("\n" + "="*40)
    print("      WHAT THE MODEL SEES (LABELS)      ")
    print("="*40 + "\n")
    
    decoded_tokens = []
    learnable_count = 0
    
    for i, (inp, lbl) in enumerate(zip(input_ids, labels)):
        if lbl == -100:
            # Masked (Prompt / Image)
            decoded_tokens.append("<mask>")
        else:
            # Learnable (Assistant Response)
            token_str = tokenizer.decode([lbl])
            decoded_tokens.append(f"\033[92m{token_str}\033[0m") # Print in GREEN
            learnable_count += 1
            
    # Join and print clean version
    clean_output = []
    mask_count = 0
    
    for tok in decoded_tokens:
        if tok == "<mask>":
            mask_count += 1
        else:
            if mask_count > 0:
                clean_output.append(f"\n[...MASKED {mask_count} TOKENS...]\n")
                mask_count = 0
            clean_output.append(tok)
            
    print("".join(clean_output))
    
    print("\n" + "="*40)
    print("             DIAGNOSIS                  ")
    print("="*40)
    
    print(f"✅ Learnable Tokens: {learnable_count}")
    
    if learnable_count < 5:
        print("❌ CRITICAL FAILURE: The model is seeing almost NO labels.")
        print("   -> The 'data_processor.py' logic is masking the Assistant's response.")
        print("   -> This explains the EOF output.")
    else:
        print("✅ Data pipeline is HEALTHY.")
        print("   -> The model IS receiving text targets (shown in GREEN above).")
        print("   -> The EOF output is likely just early-training instability.")

if __name__ == "__main__":
    main()