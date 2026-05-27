import os
import subprocess
import sys
import json
import random
import shutil
from pathlib import Path
import datetime
import torch

# ======================= CONFIGURATION =======================
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0+PTX"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

MODEL_PATH = "Qwen/Qwen3-VL-2B-Instruct" 
SOURCE_DATASET = "qwenvl/train/data_files/qwen_vla_dataset_v2.json"
OUTPUT_DIR = "./checkpoints/vla_action_prediction_v6"

# [TRAINING CONTROL]
# Set False to archive old run and start fresh
RESUME_TRAINING = True

# [OPTIMIZATION FOR SMALL DATA (700 Samples)]
# 1. Keep BS=1 to protect memory.
# 2. Lower Accumulation to 16 so we update weights 43 times per epoch.
PER_DEVICE_BATCH_SIZE = 1      
GRADIENT_ACCUMULATION_STEPS = 16

# Standard LR for fine-tuning
LEARNING_RATE = "2e-5"
MAX_LENGTH = 2048 

# Train on almost everything since we have so little data
TRAIN_RATIO =0.8
VAL_RATIO = 0.2

# [LOGGING STRATEGY]
# Log frequently so you can watch the loss drop
SAVE_STRATEGY = "steps"
EVAL_STRATEGY = "steps" 
SAVE_STEPS = 100      
LOGGING_STEPS = 1
EVAL_STEPS = 100
# =============================================================

def resolve_docker_paths(source_file):
    in_docker = os.path.exists("/workspace")
    docker_source = source_file.replace(".json", "_docker.json")
    if in_docker and os.path.exists(docker_source):
        print(f"🐳 Docker detected. Using existing docker dataset: {docker_source}")
        return docker_source, True
    elif in_docker:
        print(f"🐳 Docker detected. Will fix paths in {source_file} on the fly.")
        return source_file, True
    return source_file, False

def prepare_splits(source_file, in_docker):
    print(f"\n✂️  Preparing Data Splits from {source_file}...")
    
    if not os.path.exists(source_file):
        print(f"❌ Error: Source dataset {source_file} not found!")
        sys.exit(1)

    with open(source_file, 'r') as f:
        data = json.load(f)

    if in_docker:
        print("🔧 Docker Path Fix: Remapping paths to /workspace/CARLA_Data/...")
        fixed_data = []
        for entry in data:
            original_path = entry["image"]
            # Smart Path Fixing
            if "Town" in original_path:
                town_index = original_path.find("Town")
                suffix = original_path[town_index:] 
                new_path = os.path.join("/workspace/CARLA_Data/collected_data", suffix)
                entry["image"] = new_path
            else:
                entry_str = json.dumps(entry)
                fixed_entry_str = entry_str.replace("/home/cavlab/Barkin/VLA_project", "/workspace")
                entry = json.loads(fixed_entry_str)
            fixed_data.append(entry)
        data = fixed_data

    random.seed(42) 
    random.shuffle(data)
    
    total = len(data)
    train_count = int(total * TRAIN_RATIO)
    
    train_data = data[:train_count]
    val_data = data[train_count:]
    
    train_filename = "train_split_temp.json"
    val_filename = "val_split_temp.json"
    
    with open(train_filename, 'w') as f:
        json.dump(train_data, f, indent=2)
        
    with open(val_filename, 'w') as f:
        json.dump(val_data, f, indent=2)
        
    print(f"✅ Splits Created:")
    print(f"   Train: {len(train_data)} samples -> {train_filename}")
    print(f"   Val:   {len(val_data)} samples   -> {val_filename}\n")
    
    return train_filename, val_filename

def launch_training():
    if not RESUME_TRAINING and os.path.exists(OUTPUT_DIR):
        if os.listdir(OUTPUT_DIR):
            print(f"⚠️  RESUME_TRAINING=False. Existing checkpoints found.")
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_dir = f"{OUTPUT_DIR}_backup_{timestamp}"
            print(f"📦 Archiving old run to: {backup_dir}")
            try:
                shutil.move(OUTPUT_DIR, backup_dir)
                print("   ✅ Archive successful. Starting fresh.")
            except Exception as e:
                print(f"   ❌ Failed to move directory: {e}")
                sys.exit(1)

    source_file, in_docker = resolve_docker_paths(SOURCE_DATASET)
    train_file, val_file = prepare_splits(source_file, in_docker)

    # Auto-detect bfloat16 support and set the flag accordingly for reproducibility
    bf16_supported = False
    try:
        bf16_supported = torch.cuda.is_bf16_supported()
    except Exception:
        bf16_supported = False

    bf16_flag = str(bf16_supported)


      #"torchrun",
        #"--nproc_per_node=1",
        #"--master_port=29500",
        #"qwenvl/train/train_qwen.py
    cmd = [
  

        "python3", 
        "qwenvl/train/train_qwen.py",
        
        f"--model_name_or_path={MODEL_PATH}",
        f"--data_path={train_file}",
        f"--eval_data_path={val_file}",
        f"--output_dir={OUTPUT_DIR}",
        
        "--do_train=True",
        "--do_eval=True", 

        "--dataloader_num_workers=0", 
        
    
        f"--save_strategy={SAVE_STRATEGY}",
        f"--save_steps={SAVE_STEPS}",
        "--save_total_limit=2",
        f"--evaluation_strategy={EVAL_STRATEGY}",
        f"--eval_steps={EVAL_STEPS}",
        
        "--tune_mm_vision=False", 
        "--tune_mm_mlp=True",      
        "--tune_mm_llm=True",      
        "--data_packing=False",    
        # Set bf16 depending on hardware support (auto-detected)
        f"--bf16={bf16_flag}",
        "--gradient_checkpointing=True", 
        
        f"--per_device_train_batch_size={PER_DEVICE_BATCH_SIZE}",
        f"--per_device_eval_batch_size={PER_DEVICE_BATCH_SIZE}",
        f"--gradient_accumulation_steps={GRADIENT_ACCUMULATION_STEPS}",
        f"--model_max_length={MAX_LENGTH}",
        
        f"--learning_rate={LEARNING_RATE}",
        "--weight_decay=0.01",
        "--warmup_ratio=0.03",
        "--lr_scheduler_type=cosine",
        "--max_grad_norm=1.0",  # [CRITICAL] Clip gradients to prevent NaN in action head
        
        "--lora_enable=True",
        "--lora_r=16",
        "--lora_alpha=32",
        "--lora_dropout=0.05",
        
        f"--logging_steps={LOGGING_STEPS}",
        "--seed=42",
        
        # [CRITICAL] 15 Epochs ensures ~645 total updates
        "--num_train_epochs=4", 
        "--report_to=tensorboard", 
    ]

    print(f"🚀 Launching Qwen-VLA Training (Small Data Optimized)...")
    print(f"📊 Tensorboard Logs: {OUTPUT_DIR}")
    print(f"🔬 BF16 supported by current CUDA device: {bf16_supported}")
    print("🔎 Launch command:\n" + " ".join(cmd))
    
    env = os.environ.copy()
    # Reproducibility helpers for the subprocess (seed + deterministic kernels)
    env["PYTHONHASHSEED"] = "42"
    # Enable deterministic workspace for cuBLAS (may slow down training)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    # Help reduce CUDA memory fragmentation (can improve OOM situations)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    try:
        subprocess.run(cmd, env=env, check=True)
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)

if __name__ == "__main__":
    launch_training()