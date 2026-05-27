import os
import json
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from typing import Dict, List, Optional, Tuple
import traceback

# ============================================================
#  TUNING & SETTINGS
# ============================================================
BATCH_SIZE = 1
IMAGE_SIZE = 1084
TARGET_TOWN = "Town07"

# Combined keys: Original Scene Context + PyReason Specifics
SYMBOLIC_KEYS = [
    "vehicle_in_front",
    "poor_visibility",
    "ice_road",
    "wet_road",
    "dry_road",
    "large_vehicle_in_front",
    "small_vehicle_in_front",
    "motorcycle_in_front",
    "is_bending",
    "pedestrian_on_road",       # is_on(r, p)
    "pedestrian_on_junction",   # is_on(j, p)
    "pedestrian_crossing",      # crossing(r, p)
    "child_on_road",
    "cyclist_on_road",
    "motorcyclist_on_road",
    "horse_rider_on_road",
    "is_collision"              # is_collision(v, p)
]

SYSTEM_PROMPT = """You are analyzing a dashcam image from an autonomous vehicle (ego-vehicle) in a CARLA simulation.
Output a valid JSON object containing EXACTLY the required keys. 

Definitions:
- vehicle_in_front: true if any vehicle is directly ahead in the same lane or collision path.
- poor_visibility: true if fog, rain, darkness, or glare obstructs the view.
- ice_road/wet_road/dry_road: Mutually exclusive. Surface condition of the road.
- large/small/motorcycle_in_front: Specific type if vehicle_in_front is true.
- is_bending: true if the road ahead shows a clear curve or turn.
- pedestrian_on_road: true if a pedestrian is on or immediately adjacent to the road.
- pedestrian_on_junction: true if a pedestrian is within intersection boundaries.
- pedestrian_crossing: true if a pedestrian is actively walking across the ego-vehicle's path.
- child_on_road: true if a child-sized pedestrian is visible.
- cyclist/motorcyclist/horse_rider_on_road: true if these road users are present anywhere.
- is_collision: true if the ego-vehicle has physically contacted a pedestrian or object.

Consistency Rules:
1. If pedestrian_crossing is true, pedestrian_on_road MUST be true.
2. If child_on_road is true, pedestrian_on_road MUST be true.
3. ice_road, wet_road, and dry_road are mutually exclusive.
4. If vehicle_in_front is false, all specific vehicle types must be false.
"""

# ============================================================
#  HELPERS
# ============================================================

def find_target_sessions(root: str) -> List[str]:
    town_path = os.path.join(root, TARGET_TOWN)
    if not os.path.isdir(town_path):
        print(f"[Error] {TARGET_TOWN} not found at {town_path}")
        return []
    
    sessions = []
    for session in sorted(os.listdir(town_path)):
        session_path = os.path.join(town_path, session)
        images_path = os.path.join(session_path, "images")
        if os.path.isdir(session_path) and os.path.isdir(images_path):
            sessions.append(session_path)
    return sessions

def load_image(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail((IMAGE_SIZE, IMAGE_SIZE), resample=Image.BILINEAR)
    return img

def parse_response(text: str) -> Dict:
    clean = text.replace("```json", "").replace("```", "").strip()
    start, end = clean.find("{"), clean.rfind("}")
    if start == -1 or end == -1: 
        raise ValueError("No JSON object found in VLM output.")
    
    data = json.loads(clean[start:end + 1])
    # Ensure every key in SYMBOLIC_KEYS exists in output
    validated = {}
    for k in SYMBOLIC_KEYS:
        val = data.get(k, False)
        validated[k] = bool(val)
    return validated

# ============================================================
#  MAIN RUNNER
# ============================================================

def run(collected_data_root: str, model_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    print(f"[Runner] Model: {model_name} | Target: {TARGET_TOWN} | Res: {IMAGE_SIZE}")
    
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, 
        device_map="auto", 
        dtype=dtype, 
        trust_remote_code=True
    ).eval()

    sessions = find_target_sessions(collected_data_root)
    print(f"[Runner] Found {len(sessions)} sessions.")

    for session_path in sessions:
        images_dir = os.path.join(session_path, "images")
        image_paths = sorted([os.path.join(images_dir, f) for f in os.listdir(images_dir) 
                             if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png'}])
        
        log_file = os.path.join(session_path, "symbolic_captions.json")
        
        # Check for resume
        already_done = []
        if os.path.exists(log_file):
            with open(log_file, "r") as f:
                already_done = json.load(f).get("captions", [])
        
        done_paths = {item["image_path"] for item in already_done}
        pending_paths = [p for p in image_paths if p not in done_paths]

        if not pending_paths:
            print(f"  [Skip] {os.path.basename(session_path)} already complete.")
            continue

        print(f"\n[Session] {os.path.basename(session_path)} ({len(pending_paths)} remaining)")

        current_session_results = already_done

        for img_path in pending_paths:
            try:
                img = load_image(img_path)
                conversation = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": "Analyze the scene and return the JSON."}
                    ]}
                ]

                text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[img], return_tensors="pt").to(device)
                
                with torch.no_grad():
                    output_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
                
                input_len = inputs.input_ids.shape[1]
                decoded = processor.batch_decode(output_ids[:, input_len:], skip_special_tokens=True)[0]
                
                checks = parse_response(decoded)
                current_session_results.append({
                    "image_path": img_path, 
                    "symbolic_checks": checks
                })

                # Visual feedback for specific logic
                if checks["pedestrian_crossing"]:
                    print(f"    > Pedestrian crossing detected: {os.path.basename(img_path)}")

            except Exception as e:
                print(f"  [Error] {img_path}: {e}")
            
            # Periodic save within session to prevent data loss
            if len(current_session_results) % 10 == 0:
                with open(log_file, "w") as f:
                    json.dump({"captions": current_session_results}, f, indent=2)

        # Final session save
        with open(log_file, "w") as f:
            json.dump({"captions": current_session_results}, f, indent=2)

if __name__ == "__main__":
    run(
        collected_data_root="/home/cavlab/Barkin/VLA_project/CARLA_Data/collected_data",
        model_name="Qwen/Qwen2.5-VL-7B-Instruct"
    )