import json
import os
import random
from pathlib import Path

# Configuration
INPUT_FILE = "../sft_dataset_corrected.json" # Relative to tools/ folder
TRAIN_RATIO = 0.7
VAL_RATIO = 0.10
TEST_RATIO = 0.1
SEED = 42

def split_data():
    base_path = Path(__file__).parent
    input_path = (base_path / INPUT_FILE).resolve()
    
    if not input_path.exists():
        print(f"❌ Error: {input_path} not found.")
        return

    print(f"📂 Loading {input_path}...")
    with open(input_path, 'r') as f:
        data = json.load(f)
    
    # Shuffle consistently
    random.seed(SEED)
    random.shuffle(data)
    
    total = len(data)
    train_end = int(total * TRAIN_RATIO)
    val_end = int(total * (TRAIN_RATIO + VAL_RATIO))
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    # Save splits
    output_dir = input_path.parent
    
    splits = {
        "train.json": train_data,
        "val.json": val_data,
        "test.json": test_data
    }
    
    print("\n📊 Data Split Statistics:")
    for name, split_data in splits.items():
        out_file = output_dir / name
        with open(out_file, 'w') as f:
            json.dump(split_data, f, indent=2)
        print(f"  - {name}: {len(split_data)} samples ({len(split_data)/total:.1%})")

if __name__ == "__main__":
    split_data()