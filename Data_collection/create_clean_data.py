import os
import json
import pandas as pd
import math
from tqdm import tqdm

# ================= CONFIGURATION =================
# 1. Where is the data physically located RIGHT NOW? (For reading CSVs)
#    If running inside Docker, keep as "/workspace/..."
#    If running on Host, change to "/home/cavlab/..."
CURRENT_DATA_DIR = "./Town03/2025_11_22_23_18_28"
VLM_JSON_PATH = "/home/cavlab/Barkin/VLA_project/Qwen3VL/qwen-vl-finetune/qwenvl/train/data_files/vlm_decisions.json"

# 2. What path should be written to the JSON? (Must match Docker mount)
DOCKER_PREFIX = "/workspace/CARLA_Data/collected_data"

OUTPUT_JSON_PATH = "/home/cavlab/Barkin/VLA_project/Qwen3VL/qwen-vl-finetune/qwenvl/train/data_files/qwen_vla_dataset_clean.json"

# Drop frames below 2.0 km/h to prevent "Stop Bias"
MIN_SPEED_THRESHOLD = 2.0  
ACTION_TOKEN_PLACEHOLDER = "<ACT_TOKEN>" 

# ================= HELPER FUNCTIONS =================

def calculate_waypoint_logic(row):
    """Analyzes the navigator's 'ghost' waypoints."""
    x0, y0 = row['loc_x'], row['loc_y']
    x1, y1 = row['wp1_x'], row['wp1_y']
    x2, y2 = row['wp2_x'], row['wp2_y']
    
    # Cross Product for Curvature
    dx1, dy1 = x1 - x0, y1 - y0
    dx2, dy2 = x2 - x1, y2 - y1
    cross_prod = (dx1 * dy2) - (dy1 * dx2)
    
    steer = row['steer']
    
    if abs(cross_prod) < 0.1 and abs(steer) < 0.05:
        geometry = "linear and straight"
    elif cross_prod > 0 or steer < -0.05:
        geometry = "curving to the LEFT"
    else:
        geometry = "curving to the RIGHT"
        
    return f"The navigator's waypoints project a path {geometry}. The immediate target waypoint is positioned to guide the vehicle along this trajectory."

def generate_synthetic_perception(row):
    """
    Generates a description of the scene based purely on Physics Telemetry.
    Since we don't have the VLM JSON, we infer the scene from the car's behavior.
    """
    speed = row['speed_kmh']
    steer = row['steer']
    
    # 1. Infer Road Geometry
    if abs(steer) < 0.05:
        road_desc = "The road ahead appears straight with clear visibility."
    elif steer < -0.1:
        road_desc = "The lane curves distinctly to the left."
    else:
        road_desc = "The lane curves distinctly to the right."
        
    # 2. Infer Motion Context
    if speed > 30:
        motion_desc = "Traffic flow is fast and fluid."
    elif speed > 10:
        motion_desc = "Traffic flow is moderate."
    else:
        motion_desc = "The vehicle is moving at low speeds, likely starting from a stop or navigating a complex zone."
        
    return f"{road_desc} {motion_desc}"

def generate_deep_analysis(curr_row):
    """Generates verbose analysis of Physics + Geometry."""
    speed = curr_row['speed_kmh']
    acc_x = curr_row.get('acc_x', 0.0)
    acc_y = curr_row.get('acc_y', 0.0)
    
    if acc_x > 0.5: acc_desc = "accelerating forward"
    elif acc_x < -0.5: acc_desc = "decelerating (braking)"
    else: acc_desc = "maintaining constant velocity"
    
    lat_desc = ""
    if abs(acc_y) > 0.5:
        lat_desc = f" I am detecting distinct lateral G-forces ({acc_y:.2f}), confirming dynamic turning."

    wp_logic = calculate_waypoint_logic(curr_row)
    cmd = curr_row['road_manuevuer']
    
    return (
        f"Analyzing the vehicle state, we are currently {acc_desc} at {speed:.1f} km/h.{lat_desc} "
        f"The high-level command is to '{cmd}'. {wp_logic}"
    )

def get_reaction_plan(curr_row, prev_row):
    """Generates qualitative action plan."""
    if prev_row is None:
        return "System initializing: Calibrating control surfaces."

    # Throttle
    t_curr = curr_row['throttle']
    t_prev = prev_row['throttle']
    t_diff = t_curr - t_prev
    
    if curr_row['brake'] > 0:
        th_plan = "Due to the need for deceleration, I am engaging the brakes and cutting throttle input to zero."
    elif t_diff > 0.02:
        th_plan = f"Conditions allow for acceleration. I am increasing the throttle input (current: {t_curr:.2f}) to reach target speed."
    elif t_diff < -0.02:
        th_plan = f"To moderate speed, I am decreasing the throttle input (current: {t_curr:.2f})."
    elif t_curr > 0:
        th_plan = f"The current speed is optimal. I will maintain a steady throttle position at {t_curr:.2f}."
    else:
        th_plan = "I am releasing the throttle completely to coast, utilizing natural rolling resistance."

    # Steering
    s_curr = curr_row['steer']
    s_prev = prev_row['steer']
    
    if abs(s_curr) < 0.02:
        st_plan = "The road ahead is straight. I will keep the steering wheel centered (0.0) to maintain lane position."
    else:
        direction = "Right" if s_curr > 0 else "Left"
        if abs(s_curr) > abs(s_prev) + 0.01:
            st_plan = f"The curve is tightening. I must increase the steering angle to the {direction} (to {s_curr:.2f}) to track the waypoints."
        elif abs(s_curr) < abs(s_prev) - 0.01:
            st_plan = f"The turn is completing. I am unwinding the steering from the {direction} (to {s_curr:.2f}) to return to center."
        else:
            st_plan = f"I am holding a steady steering angle of {s_curr:.2f} to the {direction} to maintain the current arc."

    return f"{th_plan} {st_plan}"

# ================= MAIN LOGIC =================

def create_dataset():
    qwen_dataset = []
    
    # 1. Load CSV
    csv_path = os.path.join(CURRENT_DATA_DIR, "vehicle_state.csv")
    if not os.path.exists(csv_path):
        print(f"❌ CSV not found at {csv_path}")
        return
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    
    # Determine Session Suffix for Docker Path
    if "Town" in CURRENT_DATA_DIR:
        session_suffix = CURRENT_DATA_DIR[CURRENT_DATA_DIR.find("Town"):]
    else:
        session_suffix = os.path.basename(CURRENT_DATA_DIR)

    print(f"🚀 Generating Physics-Only Dataset (Frames: {len(df)})")
    
    kept_count = 0
    dropped_count = 0
    
    for i in tqdm(range(len(df))):
        curr_row = df.iloc[i]
        
        # Filter slow frames
        if curr_row['speed_kmh'] < MIN_SPEED_THRESHOLD: 
            dropped_count += 1
            continue
        
        kept_count += 1
        prev_row = df.iloc[i-1] if i > 0 else None
        
        # --- 1. PROMPT (Formal & Informative) ---
        prompt_text = (
            "<image>\n"
            "You are an autonomous driving agent. You should consider the driving scene and the provided current vehicle state information "
            "and decide on the throttle and steering values which will provide safe, efficient and comfortable driving trajectory for the passenger on board "
            "and for the other road users.\n\n"
            f"**Vehicle Telemetry:**\n"
            f"- Speed: {curr_row['speed_kmh']:.2f} km/h\n"
            f"- Acceleration Vector: (x={curr_row.get('acc_x',0):.2f}, y={curr_row.get('acc_y',0):.2f})\n"
            f"- Navigator Command: \"{curr_row['road_manuevuer']}\"\n\n"
            "**Control Guidelines:**\n"
            "- Steering: 0 to 1 is Right Turn, 0 to -1 is Left Turn.\n"
            "- Throttle: 0 (Neutral) to 1 (Full).\n"
            "Analyze the Perception, Physics, and Geometry to determine the Reaction."
        )

        # --- 2. RESPONSE (Structure Preserved) ---
        
        # A. Synthetic Perception (Inferring Scene from Data)
        perception_text = generate_synthetic_perception(curr_row)

        # B. Analysis (Physics + Geometry)
        analysis_text = generate_deep_analysis(curr_row)
        
        # C. Reaction (Action Plan)
        reaction_text = get_reaction_plan(curr_row, prev_row)
        
        narrative = (
            f"**Perception:** {perception_text}\n\n"
            f"**Analysis:** {analysis_text}\n\n"
            f"**Reaction:** {reaction_text}"
        )
        
        gpt_response = (
            f"<text>\n{narrative}\n</text>\n"
            f"<action> {ACTION_TOKEN_PLACEHOLDER} </action>"
        )

        # Final Docker Path
        rel_img_path = curr_row['img_path'].replace("\\", "/")
        final_docker_path = os.path.join(DOCKER_PREFIX, session_suffix, rel_img_path).replace("\\", "/")
        
        qwen_dataset.append({
            "image": final_docker_path,
            "action_labels": [float(curr_row['throttle']), float(curr_row['steer'])],
            "conversations": [
                {"from": "human", "value": prompt_text},
                {"from": "gpt", "value": gpt_response}
            ]
        })

    with open(OUTPUT_JSON_PATH, 'w') as f:
        json.dump(qwen_dataset, f, indent=2)
    
    print(f"✅ Saved Final V6 Dataset to {OUTPUT_JSON_PATH}")
    print(f"📊 Stats: Kept {kept_count} | Dropped {dropped_count}")
    
    if len(qwen_dataset) > 0:
        print("\n--- SAMPLE RESPONSE ---")
        print(qwen_dataset[10]['conversations'][1]['value'])

if __name__ == "__main__":
    create_dataset()