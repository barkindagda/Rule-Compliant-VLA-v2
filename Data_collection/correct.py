import json
import os
import pandas as pd
from tqdm import tqdm

# ================= CONFIGURATION =================
# This should point to the directory containing Town01, Town02, etc.
DATA_ROOT = os.path.expanduser("~/Barkin/VLA_project/CARLA_Data/collected_data")
INPUT_JSON = "./sft_dataset.json"
OUTPUT_JSON = "./sft_dataset_corrected.json"

def fix_dataset():
    if not os.path.exists(INPUT_JSON):
        print(f"Error: {INPUT_JSON} not found.")
        return
    
    with open(INPUT_JSON, "r") as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} entries.")
    
    csv_cache = {}
    correction_count = 0
    missing_csv_count = 0
    skipped_count = 0
    
    for entry in tqdm(data, desc="Processing"):
        docker_path = entry["image"]
        
        # Standardize slashes just in case
        parts = docker_path.replace("\\", "/").split("/")
        
        # Based on your ls: .../Town01/2025_12_08_.../images/file.png
        # We need the two folders above 'images'
        timestamp_folder = parts[-3]
        town_folder = parts[-4]
        img_filename = parts[-1]
        
        # Reconstruct local path
        csv_path = os.path.join(DATA_ROOT, town_folder, timestamp_folder, "vehicle_state.csv")
        
        # 1. Load and Cache CSV
        if csv_path not in csv_cache:
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                df.columns = df.columns.str.strip()
                # Match by filename only
                df['basename'] = df['img_path'].apply(lambda x: os.path.basename(x.replace("\\", "/")))
                csv_cache[csv_path] = df.set_index('basename')
            else:
                missing_csv_count += 1
                skipped_count += 1
                continue
        
        df = csv_cache[csv_path]
        
        # 2. Match image and apply logic
        if img_filename in df.index:
            row = df.loc[img_filename]
            if isinstance(row, pd.DataFrame): 
                row = row.iloc[0]
            
            raw_throttle = float(row["throttle"])
            raw_brake = float(row["brake"])
            raw_steer = float(row["steer"])
            
            # THE RULE: If throttle is 0, throttle becomes -brake
            if raw_throttle == 0 and raw_brake > 0:
                new_throttle = -abs(raw_brake)
                correction_count += 1
            else:
                new_throttle = raw_throttle
            
            # ===== NEW: Update action_labels structure =====
            # Check if action_labels is in the new format (list of 3 waypoints)
            if isinstance(entry.get("action_labels"), list) and len(entry["action_labels"]) == 3:
                # New format: [[dx1, dy1], [dx2, dy2], [dx3, dy3]]
                # We keep the waypoint structure but can apply corrections if needed
                # For now, just keep the existing waypoints as-is
                # (You may want to add waypoint correction logic here later)
                pass
            else:
                # Old format: [throttle, steer] - convert to new format
                # This shouldn't happen with your new data, but kept for safety
                entry["action_labels"] = [
                    [new_throttle, raw_steer],
                    [new_throttle, raw_steer],
                    [new_throttle, raw_steer]
                ]
        else:
            skipped_count += 1
    
    # 3. Save
    with open(OUTPUT_JSON, "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"\n--- Results ---")
    print(f"✅ Total Entries Processed: {len(data)}")
    print(f"✅ Corrections Applied (throttle=0 → -brake): {correction_count}")
    print(f"⚠️  Entries Skipped (no CSV match): {skipped_count}")
    if missing_csv_count > 0:
        print(f"❌ Missing CSV Files: {missing_csv_count}")
        print(f"   Last attempted path: {csv_path}")
    print(f"\n📁 Saved to: {OUTPUT_JSON}")

if __name__ == "__main__":
    fix_dataset()