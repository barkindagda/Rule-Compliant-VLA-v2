import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ============================== CONFIGURATION ==============================
BASE_DATASET = "/home/cavlab/Barkin/VLA_project/Qwen3VL/qwen-vl-finetune/qwenvl/train/data_files/qwen_vla_dataset_v2.json"
OUTPUT_DATASET = "/home/cavlab/Barkin/VLA_project/Qwen3VL/qwen-vl-finetune/GRPO/data_files/grpo_vla_dataset_v2.json"
VLM_DECISIONS_PATH = "/home/cavlab/Barkin/VLA_project/Qwen3VL/qwen-vl-finetune/qwenvl/train/data_files/vlm_decisions.json" 
WORKSPACE_ROOT = "/home/cavlab/Barkin/VLA_project" 

# --- THE GLOBAL DEFAULT SCHEMA ---
# This guarantees every rule exists and is safe, even if the JSON is totally empty!
DEFAULT_SYMBOLIC_CHECKS = {
    "vehicle_in_front": False,
    "large_vehicle_in_front": False,
    "small_vehicle_in_front": False,
    "motorcycle_in_front": False,
    "pedestrian_crossing": False, 
    "pedestrian_on_junction": False,
    "child_on_road": False,
    "cyclist_on_road": False,
    "motorcyclist_on_road": False,
    "horse_rider_on_road": False,
    "wet_road": False,
    "ice_road": False,
    "dry_road": True,          # Naturally defaults to dry
    "is_bending": False,
    "poor_visibility": False,
    "is_collision": False
}
# ===========================================================================

def load_json(filepath):
    if not os.path.exists(filepath):
        print(f"⚠️ Warning: JSON not found at {filepath}")
        return None
    with open(filepath, 'r') as f:
        return json.load(f)

def build_grpo_dataset():
    print(f"📦 Loading base dataset: {BASE_DATASET}")
    with open(BASE_DATASET, 'r') as f:
        base_data = json.load(f)

    grpo_dataset = []
    cache_csv = {}
    cache_sym = {}
    
    # --- 1. LOAD MASTER VLM FILE GLOBALLY ---
    print(f"🧠 Loading Master VLM Decisions from: {VLM_DECISIONS_PATH}")
    global_vlm_cache = {}
    vlm_master_data = load_json(VLM_DECISIONS_PATH)
    
    if vlm_master_data:
        vlm_list = vlm_master_data if isinstance(vlm_master_data, list) else vlm_master_data.get("decisions", [])
        for d in vlm_list:
            if "image_path" in d:
                parts = str(d["image_path"]).split('/')
                if len(parts) >= 3:
                    unique_key = f"{parts[-3]}/{parts[-1]}"
                    global_vlm_cache[unique_key] = d

    print("🔄 Merging telemetry, VLM, and symbolic states...")
    
    for item in tqdm(base_data):
        original_image_path = item["image"]
        
        # --- 2. Path Fixing ---
        if "Town" in original_image_path:
            town_index = original_image_path.find("Town")
            suffix = original_image_path[town_index:] 
            docker_image_path = os.path.join(WORKSPACE_ROOT, "CARLA_Data/collected_data", suffix)
        else:
            docker_image_path = original_image_path.replace("/home/cavlab/Barkin/VLA_project", WORKSPACE_ROOT)
            
        item["image"] = docker_image_path
        
        image_dir = os.path.dirname(docker_image_path)
        date_folder = os.path.dirname(image_dir) 
        filename = os.path.basename(docker_image_path)
        frame_id = filename.split('.')[0] # Used for bulletproof CSV matching
        
        is_town_06_07 = "Town06" in docker_image_path or "Town07" in docker_image_path

        # --- 3. Load Data Files for this Date Folder ---
        if date_folder not in cache_csv:
            csv_path = os.path.join(date_folder, "vehicle_state.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                df['frame_id'] = df['img_path'].apply(lambda x: str(os.path.basename(str(x))).split('.')[0])
                df = df.drop_duplicates(subset=['frame_id'])
                df.set_index('frame_id', inplace=True)
                cache_csv[date_folder] = df
            else:
                cache_csv[date_folder] = pd.DataFrame()

        if date_folder not in cache_sym:
            sym_path = os.path.join(date_folder, "symbolic_captions.json")
            sym_data = load_json(sym_path)
            if sym_data and "captions" in sym_data:
                cache_sym[date_folder] = {os.path.basename(c["image_path"]): c["symbolic_checks"] for c in sym_data["captions"]}
            else:
                cache_sym[date_folder] = {}

        df_state = cache_csv.get(date_folder, pd.DataFrame())
        sym_state = cache_sym.get(date_folder, {})

        # --- 4. Extract Data & Apply Conditional Logic ---
        current_speed_kmh = 0.0
        speed_limit = 50.0       
        dist_to_obstacle = 50.0  

        # A. Current Speed from CSV (Using robust frame_id)
        row = None
        if frame_id in df_state.index:
            row = df_state.loc[frame_id]
            if isinstance(row, pd.DataFrame): row = row.iloc[0] 
            
            if 'speed' in row and pd.notna(row['speed']):
                current_speed_kmh = float(row['speed']) * 3.6
            elif 'speed_kmh' in row and pd.notna(row['speed_kmh']):
                current_speed_kmh = float(row['speed_kmh'])

        # B. Symbolic Checks (The Automated Fallback Loop)
        # Start with a fresh copy of the perfectly safe defaults
        sym_checks_out = DEFAULT_SYMBOLIC_CHECKS.copy()

        if filename in sym_state:
            checks = sym_state[filename]
            
            # Dynamically overwrite the default ONLY if the key exists in the JSON
            for key in sym_checks_out.keys():
                if key in checks:
                    sym_checks_out[key] = checks[key]
            
            # Special case: Combine pedestrian logic if "pedestrian_on_road" was used instead
            if checks.get("pedestrian_on_road", False):
                sym_checks_out["pedestrian_crossing"] = True

        # Extract triggers for our distance logic
        veh_front = sym_checks_out["vehicle_in_front"]
        ped_crossing = sym_checks_out["pedestrian_crossing"]

        # C. Conditional Logic: Distance Overwrites
        if veh_front or ped_crossing:
            dist_to_obstacle = 20.0 

        if is_town_06_07:
            if row is not None:
                if 'speed_limit' in row and pd.notna(row['speed_limit']):
                    speed_limit = float(row['speed_limit'])
                
                if (veh_front or ped_crossing) and 'dist_to_ped' in row and pd.notna(row['dist_to_ped']):
                    dist_to_obstacle = float(row['dist_to_ped'])
        else:
            date_folder_name = os.path.basename(date_folder)
            unique_frame_key = f"{date_folder_name}/{filename}"
            
            if unique_frame_key in global_vlm_cache:
                v_decisions = global_vlm_cache[unique_frame_key]
                
                vlm_limit = v_decisions.get("v_limit_traffic", "None")
                if str(vlm_limit).lower() != "none" and vlm_limit is not None:
                    try:
                        speed_limit = float(vlm_limit)
                    except ValueError:
                        pass
                        
                if veh_front:
                    vlm_dist = v_decisions.get("dist_lead_vlm", "None")
                    if str(vlm_dist).lower() != "none" and vlm_dist is not None:
                        try:
                            dist_to_obstacle = float(vlm_dist)
                        except ValueError:
                            pass

        # --- 5. INJECT INTO MEGA-JSON ---
        item["current_speed_kmh"] = current_speed_kmh
        item["speed_limit"] = speed_limit
        item["dist_to_obstacle"] = dist_to_obstacle
        item["symbolic_checks"] = sym_checks_out

        grpo_dataset.append(item)

    print(f"\n✅ Successfully merged {len(grpo_dataset)} frames.")
    print(f"💾 Saving to {OUTPUT_DATASET}...")
    
    os.makedirs(os.path.dirname(OUTPUT_DATASET), exist_ok=True)
    with open(OUTPUT_DATASET, 'w') as f:
        json.dump(grpo_dataset, f, indent=2)
    print("🎉 Done! You are ready to launch Continuous GRPO.")

if __name__ == "__main__":
    build_grpo_dataset()