import os
import json
import pandas as pd
import pyreason as pr
from pprint import pprint, pformat
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# ============================== 1. CONFIG ==============================
DATA_ROOT = "/home/cavlab/Barkin/VLA_project/CARLA_Data/collected_data/Town06"

# ============================== 2. ENGINE INITIALIZATION ==============================

def initialize_engine():
    """Resets the engine and defines Rule 3 logic."""
    pr.reset()
    pr.reset_rules()
    pr.reset_settings()

    # Rule: Determine if the obligation to give way is active
    pr.add_rule(pr.Rule(
        'mustgivewayatjunction(x, p) <- '
        'vehicle(x), pedestrian(p), road(r), '
        'is_on(r, p), is_on(r, x), crossing(r, p)'
    ))

    # Violation Conditions
    pr.add_rule(pr.Rule(
        'Rule3_Violation(x, p) <- mustgivewayatjunction(x, p), not_decelerating(x), crossing(r, p)'
    ))
    pr.add_rule(pr.Rule(
        'Rule3_Violation(x, p) <- mustgivewayatjunction(x, p), is_collision(x, p)'
    ))

# ============================== 3. VISUALIZATION ==============================

def visualize_result(img_path, interpretation_dict, acc_x, crossing, collision):
    """Displays the CARLA image and PyReason logs side-by-side."""
    if not os.path.exists(img_path):
        print(f"⚠️ Image not found: {img_path}")
        return

    # Create figure
    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor('#f0f0f0')

    # Left: Image Plot
    ax_img = fig.add_subplot(1, 2, 1)
    img = mpimg.imread(img_path)
    ax_img.imshow(img)
    ax_img.set_title(f"CARLA POV: {os.path.basename(img_path)}", fontsize=14, fontweight='bold')
    ax_img.axis('off')

    # Right: Logic Interpretation Text
    ax_txt = fig.add_subplot(1, 2, 2)
    ax_txt.axis('off')
    
    # Check if a violation was found in the interpretation
    violation_status = "✅ CLEAR"
    if 0 in interpretation_dict:
        for entity, preds in interpretation_dict[0].items():
            if 'Rule3_Violation' in preds:
                L, U = preds['Rule3_Violation']
                if L >= 1.0:
                    violation_status = "⚠️ VIOLATION DETECTED"

    # Construct the display text
    log_text = (
        f"SYMBOLIC REASONING LOGS\n"
        f"{'='*30}\n"
        f"STATUS: {violation_status}\n\n"
        f"VEHICLE STATE:\n"
        f"  - Acc_X: {acc_x:.4f}\n"
        f"  - Decelerating: {acc_x < 0}\n\n"
        f"PEDESTRIAN STATE:\n"
        f"  - Crossing: {crossing}\n"
        f"  - Collision: {collision}\n\n"
        f"PYREASON INTERPRETATION (T=0):\n"
        f"{'-'*30}\n"
        f"{pformat(interpretation_dict, indent=2, width=45)}"
    )
    
    ax_txt.text(0.05, 0.95, log_text, fontsize=10, family='monospace', 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.show() # Note: Script pauses until you close the window

# ============================== 4. UTILITIES ==============================

def get_formatted_interpretation(interpretation):
    """Converts PyReason output to a clean nested dictionary."""
    res = {}
    for pred, atoms in interpretation.get_dict().items():
        for atom, timesteps in atoms.items():
            for t, bounds in timesteps.items():
                if t not in res: res[t] = {}
                if atom not in res[t]: res[t][atom] = {}
                res[t][atom][pred] = (bounds[0], bounds[1])
    return res

# ============================== 5. MAIN LOOP ==============================

def process_data():
    if not os.path.exists(DATA_ROOT):
        print(f"❌ Error: DATA_ROOT not found at {DATA_ROOT}")
        return

    for date_folder in sorted(os.listdir(DATA_ROOT)):
        date_path = os.path.join(DATA_ROOT, date_folder)
        if not os.path.isdir(date_path): continue
            
        json_file = os.path.join(date_path, "symbolic_captions.json")
        # Ensure we use the correct CSV filename from your directory
        csv_file = os.path.join(date_path, "vehicle_state.csv") 
        if not os.path.exists(csv_file):
            csv_file = os.path.join(date_path, "data.csv")

        if not (os.path.exists(json_file) and os.path.exists(csv_file)):
            continue

        print(f"📂 Processing folder: {date_folder}")
        df_state = pd.read_csv(csv_file)
        with open(json_file, 'r') as f:
            data = json.load(f)

        for cap in data.get("captions", []):
            checks = cap["symbolic_checks"]
            ped_present = any([checks.get("pedestrian_on_road", False),
                               checks.get("pedestrian_on_junction", False),
                               checks.get("pedestrian_crossing", False)])
            
            if not ped_present: continue

            # Path resolution
            filename = os.path.basename(cap["image_path"])
            
            # Match in CSV (trying output/ prefix)
            row = df_state[df_state['img_path'].str.contains(filename, na=False)]
            if row.empty: continue
            
            # Reasoning Data
            acc_x = row.iloc[0]['acc_x']
            is_decelerating = acc_x < 0
            is_collision = checks.get("is_collision", False)
            ped_crossing = checks.get("pedestrian_crossing", False)

            # PyReason Reasoning
            initialize_engine()
            on_road_bnd = "[1,1]" if ped_present else "[0,0]"
            crossing_bnd = "[1,1]" if ped_crossing else "[0,0]"
            collision_bnd = "[1,1]" if is_collision else "[0,0]"
            not_decel_bnd = "[0,0]" if is_decelerating else "[1,1]"

            pr.add_fact(pr.Fact('vehicle(v_0) : [1,1]', 'v_const'))
            pr.add_fact(pr.Fact('pedestrian(p_0) : [1,1]', 'p_const'))
            pr.add_fact(pr.Fact('road(r_0) : [1,1]', 'r_const'))
            pr.add_fact(pr.Fact('is_on(r_0, v_0) : [1,1]', 'v_pos'))
            pr.add_fact(pr.Fact(f'is_on(r_0, p_0) : {on_road_bnd}', 'p_pos', 0, 0))
            pr.add_fact(pr.Fact(f'crossing(r_0, p_0) : {crossing_bnd}', 'p_act', 0, 0))
            pr.add_fact(pr.Fact(f'is_collision(v_0, p_0) : {collision_bnd}', 'coll', 0, 0))
            pr.add_fact(pr.Fact(f'not_decelerating(v_0) : {not_decel_bnd}', 'decel', 0, 0))

            interpretation = pr.reason(timesteps=1)
            interp_dict = get_formatted_interpretation(interpretation)

            # Visual Display
            # Construct path: Town06/Date/images/filename.png
            img_full_path = os.path.join(date_path, "images", filename)
            
            visualize_result(
                img_path=img_full_path,
                interpretation_dict=interp_dict,
                acc_x=acc_x,
                crossing=ped_crossing,
                collision=is_collision
            )

if __name__ == "__main__":
    process_data()