import os
import subprocess
import sys
import json
import random
import shutil
from pathlib import Path

# ======================= CONFIGURATION =======================
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0+PTX"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

MODEL_PATH = "Qwen/Qwen3-VL-2B-Instruct" 
SOURCE_DATASET = "qwen_vla_dataset.json"
OUTPUT_DIR = "./checkpoints/vla_pilot_run"

# [OPTIMIZATION]
# Batch Size 1 protects your GPU memory.
# Accumulation 32 simulates Batch Size 32 for stable convergence.
PER_DEVICE_BATCH_SIZE = 1      
GRADIENT_ACCUMULATION_STEPS = 32

LEARNING_RATE = "2e-5"
MAX_LENGTH = 2048 
TRAIN_RATIO = 0.70
VAL_RATIO = 0.30

# [LOGGING STRATEGY]
# We eval every 200 steps to see progress sooner.
SAVE_STRATEGY = "steps"
EVAL_STRATEGY = "steps"
SAVE_STEPS = 200    
EVAL_STEPS = 200    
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
        print("🔧 Adjusting paths from Host -> Docker (/workspace)...")
        fixed_data = []
        for entry in data:
            entry_str = json.dumps(entry)
            fixed_entry_str = entry_str.replace("/home/cavlab/Barkin/VLA_project", "/workspace")
            fixed_data.append(json.loads(fixed_entry_str))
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
    source_file, in_docker = resolve_docker_paths(SOURCE_DATASET)
    train_file, val_file = prepare_splits(source_file, in_docker)

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--master_port=29500",
        "qwenvl/train/train_qwen.py", 
        
        f"--model_name_or_path={MODEL_PATH}",
        f"--data_path={train_file}",
        f"--eval_data_path={val_file}",
        f"--output_dir={OUTPUT_DIR}",
        
        "--do_train=True",
        "--do_eval=True",
        
        f"--save_strategy={SAVE_STRATEGY}",
        f"--eval_strategy={EVAL_STRATEGY}",
        f"--eval_steps={EVAL_STEPS}",
        f"--save_steps={SAVE_STEPS}",
        "--save_total_limit=2",
        "--load_best_model_at_end=True",
        "--metric_for_best_model=loss",
        
        "--tune_mm_llm=True",
        "--tune_mm_vision=False", 
        "--tune_mm_mlp=True",      
        "--data_packing=False",    
        
        "--bf16=True",             
        "--gradient_checkpointing=True", 
        
        f"--per_device_train_batch_size={PER_DEVICE_BATCH_SIZE}",
        f"--per_device_eval_batch_size={PER_DEVICE_BATCH_SIZE}",
        f"--gradient_accumulation_steps={GRADIENT_ACCUMULATION_STEPS}",
        f"--model_max_length={MAX_LENGTH}",
        
        f"--learning_rate={LEARNING_RATE}",
        "--weight_decay=0.01",
        "--warmup_ratio=0.03",
        "--lr_scheduler_type=cosine",
        
        "--lora_enable=True",
        "--lora_r=16",
        "--lora_alpha=32",
        "--lora_dropout=0.05",
        
        "--logging_steps=1",
        
        # [CRITICAL] Enable Tensorboard Logging
        "--report_to=tensorboard", 
    ]

    print("🚀 Launching Qwen-VLA Training...")
    print(f"📊 Tensorboard Logs: {OUTPUT_DIR}")
    print(f"📝 Text Logs: {OUTPUT_DIR}/validation_log.txt")
    
    env = os.environ.copy()
    try:
        subprocess.run(cmd, env=env, check=True)
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)

if __name__ == "__main__":
    launch_training()