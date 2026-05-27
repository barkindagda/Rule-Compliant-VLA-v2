import os
import json
import pandas as pd
import pyreason as pr
from pprint import pprint
import numba

# ============================== 1. CONFIG ==============================
DATA_ROOT      = "/home/cavlab/Barkin/VLA_project/CARLA_Data/collected_data"
FIXED_DISTANCE = 5.0
BASE_SD        = 0.15
MULTIPLY_FACTOR = 10.0
HALF           = 0.5

TRAFFIC_S1, TRAFFIC_S2         = 1.0, 1.5
VISIB_S1,   VISIB_S2           = 2.0, 1.0
ROAD_S1,    ROAD_S2,  ROAD_S3  = 3.0, 2.0, 1.0
VEH_S1,     VEH_S2,   VEH_S3   = 3.0, 2.0, 1.0

# ============================== 2. ANNOTATION FUNCTIONS ==============================

@numba.njit
def min_bounds(annotations, weights):
    min_l, min_u = 1.0, 1.0
    for i in range(len(annotations)):
        ann_list = annotations[i]
        if len(ann_list) > 0:
            if ann_list[0].lower < min_l: min_l = ann_list[0].lower
            if ann_list[0].upper < min_u: min_u = ann_list[0].upper
    return min_l, min_u

@numba.njit
def check_rule_126_violation_soft(annotations, weights):
    scales = [TRAFFIC_S1, TRAFFIC_S2, VISIB_S1, VISIB_S2, ROAD_S1, ROAD_S2, ROAD_S3, VEH_S1, VEH_S2, VEH_S3]
    means = []
    for i in range(3, 13):
        if i < len(annotations) and len(annotations[i]) > 0:
            means.append(HALF * (annotations[i][0].lower + annotations[i][0].upper))
        else:
            means.append(0.0)
    
    factors = [(means[i], scales[i]) for i in range(len(means))]
    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            if factors[j][0] > factors[i][0]:
                factors[i], factors[j] = factors[j], factors[i]

    best_scale = max(factors[0][1], factors[1][1], factors[2][1])
    required_sd = BASE_SD * best_scale * MULTIPLY_FACTOR
    return (1.0, 1.0) if FIXED_DISTANCE < required_sd else (0.0, 0.0)

# ============================== 3. ENGINE INITIALIZATION ==============================

def initialize_engine():
    pr.reset()
    pr.reset_rules()
    pr.reset_settings()
    pr.add_annotation_function(min_bounds)
    pr.add_annotation_function(check_rule_126_violation_soft)

    # Sub-rules
    rules = [
        'traffic_factor_s1(x) : min_bounds <- ego_vehicle(x) : [0,1], other_vehicle(y) : [0,1], front_of(y,x) : [0,1], slow_down(y) : [0,1]',
        'traffic_factor_s2(x) : min_bounds <- ego_vehicle(x) : [0,1], other_vehicle(y) : [0,1], front_of(y,x) : [0,1], not_slow_down(y) : [0,1]',
        'visibility_factor_s1(x) : min_bounds <- ego_vehicle(x) : [0,1], poor_visibility(x) : [0,1]',
        'visibility_factor_s2(x) : min_bounds <- ego_vehicle(x) : [0,1], not_poor_visibility(x) : [0,1]',
        'road_condition_factor_s1(x) : min_bounds <- ego_vehicle(x) : [0,1], ice_road(x) : [0,1]',
        'road_condition_factor_s2(x) : min_bounds <- ego_vehicle(x) : [0,1], wet_road(x) : [0,1]',
        'road_condition_factor_s3(x) : min_bounds <- ego_vehicle(x) : [0,1], dry_road(x) : [0,1]',
        'vehicle_factor_s1(x) : min_bounds <- other_vehicle(y) : [0,1], front_of(y,x) : [0,1], large_vehicle(y) : [0,1]',
        'vehicle_factor_s2(x) : min_bounds <- other_vehicle(y) : [0,1], front_of(y,x) : [0,1], motorcycle(y) : [0,1]',
        'vehicle_factor_s3(x) : min_bounds <- other_vehicle(y) : [0,1], front_of(y,x) : [0,1], small_vehicle(y) : [0,1]',
        'rule_126_violation(x) : check_rule_126_violation_soft <- ego_vehicle(x) : [0,1], other_vehicle(y) : [0,1], front_of(y,x) : [0,1], traffic_factor_s1(x) : [0,1], traffic_factor_s2(x) : [0,1], visibility_factor_s1(x) : [0,1], visibility_factor_s2(x) : [0,1], road_condition_factor_s1(x) : [0,1], road_condition_factor_s2(x) : [0,1], road_condition_factor_s3(x) : [0,1], vehicle_factor_s1(x) : [0,1], vehicle_factor_s2(x) : [0,1], vehicle_factor_s3(x) : [0,1]'
    ]
    for r in rules: pr.add_rule(pr.Rule(r))

# ============================== 4. UTILITIES ==============================

def get_formatted_interpretation(interpretation):
    res = {}
    for pred, atoms in interpretation.get_dict().items():
        for atom, timesteps in atoms.items():
            for t, bounds in timesteps.items():
                if t not in res: res[t] = {}
                if atom not in res[t]: res[t][atom] = {}
                res[t][atom][pred] = (bounds[0], bounds[1])
    return res

# ============================== 5. PROCESSING LOOP ==============================

def process_data():
    for town in sorted(os.listdir(DATA_ROOT)):
        town_path = os.path.join(DATA_ROOT, town)
        if not os.path.isdir(town_path): continue

        for run_folder in sorted(os.listdir(town_path)):
            run_path = os.path.join(town_path, run_folder)
            json_file = os.path.join(run_path, "symbolic_captions.json")
            csv_file = os.path.join(run_path, "vehicle_state.csv")

            if not (os.path.exists(json_file) and os.path.exists(csv_file)): continue

            # Load CSV data once per run
            df_state = pd.read_csv(csv_file)
            with open(json_file, 'r') as f: data = json.load(f)

            print(f"\n📂 RUN: {town}/{run_folder}")

            for cap in data.get("captions", []):
                img_rel_path = cap["image_path"].split('/')[-2:] # e.g. ["images", "000000.png"]
                img_match_str = "/".join(img_rel_path)
                checks = cap["symbolic_checks"]

                if not checks.get("vehicle_in_front", False): continue

                # Get deceleration from CSV
                row = df_state[df_state['img_path'] == img_match_str]
                # If acc_x < 0, it is slowing down
                is_slowing = (row['acc_x'].values[0] < 0) if not row.empty else False

                initialize_engine()

                # Facts
                pr.add_fact(pr.Fact('ego_vehicle(v_0) : [1,1]', 'ego'))
                pr.add_fact(pr.Fact(f'poor_visibility(v_0) : [{"1,1" if checks.get("poor_visibility") else "0,0"}]', 'vis'))
                pr.add_fact(pr.Fact(f'not_poor_visibility(v_0) : [{"0,0" if checks.get("poor_visibility") else "1,1"}]', 'nvis'))
                pr.add_fact(pr.Fact(f'dry_road(v_0) : [{"1,1" if checks.get("dry_road") else "0,0"}]', 'dry'))
                pr.add_fact(pr.Fact(f'wet_road(v_0) : [{"1,1" if checks.get("wet_road") else "0,0"}]', 'wet'))
                pr.add_fact(pr.Fact(f'ice_road(v_0) : [{"1,1" if checks.get("ice_road") else "0,0"}]', 'ice'))
                
                pr.add_fact(pr.Fact('other_vehicle(v_1) : [1,1]', 'oth'))
                pr.add_fact(pr.Fact('front_of(v_1, v_0) : [1,1]', 'fnt'))

                # Logic: Assume small vehicle if nothing else specified
                is_l = checks.get("large_vehicle_in_front", False)
                is_m = checks.get("motorcycle_in_front", False)
                is_s = checks.get("small_vehicle_in_front", False) or (not is_l and not is_m)

                pr.add_fact(pr.Fact(f'large_vehicle(v_1) : [{"1,1" if is_l else "0,0"}]', 'lrg'))
                pr.add_fact(pr.Fact(f'motorcycle(v_1) : [{"1,1" if is_m else "0,0"}]', 'mot'))
                pr.add_fact(pr.Fact(f'small_vehicle(v_1) : [{"1,1" if is_s else "0,0"}]', 'sml'))

                pr.add_fact(pr.Fact(f'slow_down(v_1) : [{"1,1" if is_slowing else "0,0"}]', 'slw'))
                pr.add_fact(pr.Fact(f'not_slow_down(v_1) : [{"0,0" if is_slowing else "1,1"}]', 'nslw'))

                # Reasoning
                interpretation = pr.reason(timesteps=5)
                print(f"\n🖼️  Image: {os.path.basename(img_match_str)}")
                pprint(get_formatted_interpretation(interpretation))

if __name__ == "__main__":
    process_data()