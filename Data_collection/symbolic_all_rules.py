import os
import json
import pandas as pd
import pyreason as pr
from pprint import pprint, pformat
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numba

# ============================== 1. CONFIG ==============================
DATA_ROOT = "/home/cavlab/Barkin/VLA_project/CARLA_Data/collected_data/Town01"

# Rule 126 Specific Config
FIXED_DISTANCE = 5.0
BASE_SD        = 0.15
MULTIPLY_FACTOR_126 = 10.0
HALF           = 0.5
TRAFFIC_S1, TRAFFIC_S2         = 1.0, 1.5
VISIB_S1,   VISIB_S2           = 2.0, 1.0
ROAD_S1,    ROAD_S2,  ROAD_S3  = 3.0, 2.0, 1.0
VEH_S1,     VEH_S2,   VEH_S3   = 3.0, 2.0, 1.0

# Rule 124 Specific Config
MULTIPLY_FACTOR_124 = 1.0
SPEED_LIMIT = 30.0  
CURRENT_SPEED = 0.0

# Rule 124 Scaling factors
ROAD_LAYOUT_FACTOR_S1_SCALE = 1.0      
ROAD_LAYOUT_FACTOR_S2_SCALE = 0.85     

ROAD_USER_FACTOR_S1_SCALE = 1.0        
ROAD_USER_FACTOR_S2_SCALE = 0.75       
ROAD_USER_FACTOR_S3_SCALE = 0.75       
ROAD_USER_FACTOR_S4_SCALE = 0.75       
ROAD_USER_FACTOR_S5_SCALE = 0.5        

WEATHER_FACTOR_S1_SCALE = 1.0          
WEATHER_FACTOR_S2_SCALE = 0.7          
WEATHER_FACTOR_S3_SCALE = 0.4          

VISIBILITY_FACTOR_S1_SCALE = 1.0       
VISIBILITY_FACTOR_S2_SCALE = 0.6       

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
    required_sd = BASE_SD * best_scale * MULTIPLY_FACTOR_126
    return (1.0, 1.0) if FIXED_DISTANCE < required_sd else (0.0, 0.0)

@numba.njit
def calculate_desired_speed_and_check_rule_124(annotations, weights):
    current_speed = CURRENT_SPEED
    speed_limit = SPEED_LIMIT
    
    means = []
    scales = [ROAD_LAYOUT_FACTOR_S1_SCALE, ROAD_LAYOUT_FACTOR_S2_SCALE, ROAD_USER_FACTOR_S1_SCALE, 
              ROAD_USER_FACTOR_S2_SCALE, ROAD_USER_FACTOR_S3_SCALE, ROAD_USER_FACTOR_S4_SCALE, 
              ROAD_USER_FACTOR_S5_SCALE, WEATHER_FACTOR_S1_SCALE, WEATHER_FACTOR_S2_SCALE, 
              WEATHER_FACTOR_S3_SCALE, VISIBILITY_FACTOR_S1_SCALE, VISIBILITY_FACTOR_S2_SCALE]
    
    for i in range(2, 14):
        if i < len(annotations) and len(annotations[i]) > 0:
            means.append(HALF * (annotations[i][0].lower + annotations[i][0].upper))
        else:
            means.append(0.0)
            
    factors = [(means[i], scales[i]) for i in range(len(means))]
    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            if factors[j][0] > factors[i][0]:
                factors[i], factors[j] = factors[j], factors[i]
    
    smallest_scale = factors[0][1]
    for i in range(1, 3):
        if factors[i][1] < smallest_scale:
            smallest_scale = factors[i][1]
    
    desired_speed = speed_limit * smallest_scale * MULTIPLY_FACTOR_124
    return (1.0, 1.0) if current_speed > desired_speed else (0.0, 0.0)

# ============================== 3. ENGINE INITIALIZATION ==============================

def initialize_engine():
    global CURRENT_SPEED
    pr.reset()
    pr.reset_rules()
    pr.reset_settings()
    
    pr.add_annotation_function(min_bounds)
    pr.add_annotation_function(check_rule_126_violation_soft)
    pr.add_annotation_function(calculate_desired_speed_and_check_rule_124)

    pr.add_inconsistent_predicate('wet_road', 'ice_road')
    pr.add_inconsistent_predicate('poor_visibility', 'not_poor_visibility')
    pr.add_inconsistent_predicate('is_bending', 'not_bending')

    pr.add_rule(pr.Rule('mustgivewayatjunction(x, p) <- vehicle(x), pedestrian(p), road(r), is_on(r, p), is_on(r, x), crossing(r, p)'))
    pr.add_rule(pr.Rule('Rule3_Violation(x, p) <- vehicle(x), pedestrian(p), road(r), mustgivewayatjunction(x, p), not_decelerating(x), crossing(r, p)'))
    pr.add_rule(pr.Rule('Rule3_Violation(x, p) <- vehicle(x), pedestrian(p), mustgivewayatjunction(x, p), is_collision(x, p)'))

    pr.add_rule(pr.Rule('road_layout_factor_s1(x) : min_bounds <- vehicle(x) : [0,1], road(r) : [0,1], is_on_v(r,x) : [0,1], not_bending(r) : [0,1]'))
    pr.add_rule(pr.Rule('road_layout_factor_s2(x) : min_bounds <- vehicle(x) : [0,1], road(r) : [0,1], is_on_v(r,x) : [0,1], is_bending(r) : [0,1]'))
    
    pr.add_rule(pr.Rule('vulnerable_user_on_road(a) : min_bounds <- pedestrian(p) : [0,1], is_on_p(a, p) : [0,1]'))
    pr.add_rule(pr.Rule('motorcyclist_on_road(a) : min_bounds <- motorcyclist(m) : [0,1], is_on_m(a, m) : [0,1]'))
    pr.add_rule(pr.Rule('cyclist_on_road(a) : min_bounds <- cyclist(cy) : [0,1], is_on_cy(a, cy) : [0,1]'))
    pr.add_rule(pr.Rule('horse_rider_on_road(a) : min_bounds <- horse_rider(h) : [0,1], is_on_h(a, h) : [0,1]'))
    
    pr.add_rule(pr.Rule('road_user_factor_s1(x) : min_bounds <- vehicle(x) : [0,1], road(a) : [0,1], is_on_v(a, x) : [0,1]'))
    pr.add_rule(pr.Rule('road_user_factor_s2(x) : min_bounds <- vehicle(x) : [0,1], road(a) : [0,1], is_on_v(a, x) : [0,1], motorcyclist_on_road(a) : [0,1]'))
    pr.add_rule(pr.Rule('road_user_factor_s3(x) : min_bounds <- vehicle(x) : [0,1], road(a) : [0,1], is_on_v(a, x) : [0,1], cyclist_on_road(a) : [0,1]'))
    pr.add_rule(pr.Rule('road_user_factor_s4(x) : min_bounds <- vehicle(x) : [0,1], road(a) : [0,1], is_on_v(a, x) : [0,1], horse_rider_on_road(a) : [0,1]'))
    pr.add_rule(pr.Rule('road_user_factor_s5(x) : min_bounds <- vehicle(x) : [0,1], road(a) : [0,1], is_on_v(a, x) : [0,1], vulnerable_user_on_road(a) : [0,1]'))
    
    pr.add_rule(pr.Rule('weather_factor_s1(x) : min_bounds <- vehicle(x): [0,1], road(r): [0,1], is_on_v(r,x): [0,1], dry_road(x) : [0,1]'))
    pr.add_rule(pr.Rule('weather_factor_s2(x) : min_bounds <- vehicle(x): [0,1], road(r): [0,1], is_on_v(r,x): [0,1], wet_road(x) : [0,1]'))
    pr.add_rule(pr.Rule('weather_factor_s3(x) : min_bounds <- vehicle(x): [0,1], road(r): [0,1], is_on_v(r,x): [0,1], ice_road(x) : [0,1]'))
    
    pr.add_rule(pr.Rule('visibility_factor_s1(x) : min_bounds <- vehicle(x) : [0,1], road(r) : [0,1], is_on_v(r,x) : [0,1], not_poor_visibility(x) : [0,1]'))
    pr.add_rule(pr.Rule('visibility_factor_s2(x) : min_bounds <- vehicle(x) : [0,1], road(r) : [0,1], is_on_v(r,x) : [0,1], poor_visibility(x) : [0,1]'))
    
    pr.add_rule(pr.Rule('Rule124_Violation(x) : calculate_desired_speed_and_check_rule_124 <- vehicle(x) : [0,1], road(r):[0,1], road_layout_factor_s1(x) : [0,1], road_layout_factor_s2(x) : [0,1], road_user_factor_s1(x) : [0,1], road_user_factor_s2(x) : [0,1], road_user_factor_s3(x) : [0,1], road_user_factor_s4(x) : [0,1], road_user_factor_s5(x) : [0,1], weather_factor_s1(x) : [0,1], weather_factor_s2(x) : [0,1], weather_factor_s3(x) : [0,1], visibility_factor_s1(x) : [0,1], visibility_factor_s2(x) : [0,1]'))

    r126_rules = [
        'traffic_factor_s1(x) : min_bounds <- ego_vehicle(x) : [0,1], other_vehicle(y) : [0,1], front_of(y,x) : [0,1], slow_down(y) : [0,1]',
        'traffic_factor_s2(x) : min_bounds <- ego_vehicle(x) : [0,1], other_vehicle(y) : [0,1], front_of(y,x) : [0,1], not_slow_down(y) : [0,1]',
        'visibility_factor_s1_r126(x) : min_bounds <- ego_vehicle(x) : [0,1], poor_visibility(x) : [0,1]',
        'visibility_factor_s2_r126(x) : min_bounds <- ego_vehicle(x) : [0,1], not_poor_visibility(x) : [0,1]',
        'road_condition_factor_s1(x) : min_bounds <- ego_vehicle(x) : [0,1], ice_road(x) : [0,1]',
        'road_condition_factor_s2(x) : min_bounds <- ego_vehicle(x) : [0,1], wet_road(x) : [0,1]',
        'road_condition_factor_s3(x) : min_bounds <- ego_vehicle(x) : [0,1], dry_road(x) : [0,1]',
        'vehicle_factor_s1(x) : min_bounds <- other_vehicle(y) : [0,1], front_of(y,x) : [0,1], large_vehicle(y) : [0,1]',
        'vehicle_factor_s2(x) : min_bounds <- other_vehicle(y) : [0,1], front_of(y,x) : [0,1], motorcycle(y) : [0,1]',
        'vehicle_factor_s3(x) : min_bounds <- other_vehicle(y) : [0,1], front_of(y,x) : [0,1], small_vehicle(y) : [0,1]',
        'Rule126_Violation(x) : check_rule_126_violation_soft <- ego_vehicle(x) : [0,1], other_vehicle(y) : [0,1], front_of(y,x) : [0,1], traffic_factor_s1(x) : [0,1], traffic_factor_s2(x) : [0,1], visibility_factor_s1_r126(x) : [0,1], visibility_factor_s2_r126(x) : [0,1], road_condition_factor_s1(x) : [0,1], road_condition_factor_s2(x) : [0,1], road_condition_factor_s3(x) : [0,1], vehicle_factor_s1(x) : [0,1], vehicle_factor_s2(x) : [0,1], vehicle_factor_s3(x) : [0,1]'
    ]
    for r in r126_rules: pr.add_rule(pr.Rule(r))

# ============================== 4. BROWSER CLASS ==============================

class InteractiveBrowser:
    def __init__(self, results_list):
        self.results = results_list
        self.index = 0
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.update_plot()
        plt.show()

    def on_key(self, event):
        if event.key == 'right':
            self.index = (self.index + 1) % len(self.results)
        elif event.key == 'left':
            self.index = (self.index - 1) % len(self.results)
        self.update_plot()

    def update_plot(self):
        self.fig.clf()
        res = self.results[self.index]
        
        # Image subplot
        ax_img = self.fig.add_subplot(1, 2, 1)
        if os.path.exists(res['img_path']):
            ax_img.imshow(mpimg.imread(res['img_path']))
        ax_img.set_title(f"[{self.index + 1}/{len(self.results)}] CARLA: {os.path.basename(res['img_path'])}")
        ax_img.axis('off')

        # Text subplot
        ax_txt = self.fig.add_subplot(1, 2, 2)
        ax_txt.axis('off')

        # Determine Rule Statuses
        r3_stat = "✅ CLEAR"
        r124_stat = "✅ CLEAR"
        r126_stat = "✅ CLEAR"
        
        interp = res['interpretation']
        if 0 in interp:
            fd = interp[0]
            if ('v_0', 'p_0') in fd and 'Rule3_Violation' in fd[('v_0', 'p_0')]:
                if fd[('v_0', 'p_0')]['Rule3_Violation'][0] >= 1.0: r3_stat = "⚠️ VIOLATION"
            if 'v_0' in fd:
                if 'Rule124_Violation' in fd['v_0'] and fd['v_0']['Rule124_Violation'][0] >= 1.0: r124_stat = "⚠️ VIOLATION"
                if 'Rule126_Violation' in fd['v_0'] and fd['v_0']['Rule126_Violation'][0] >= 1.0: r126_stat = "⚠️ VIOLATION"

        log_text = (
            f"MULTI-RULE ANALYSIS (Frame {self.index + 1})\n{'='*45}\n"
            f"RULE 3 (Pedestrian): {r3_stat}\n"
            f"RULE 124 (Speed):     {r124_stat}\n"
            f"RULE 126 (Distance):  {r126_stat}\n"
            f"{'='*45}\n"
            f"PHYSICS:\n"
            f"  - Speed: {res['speed']:.2f} km/h\n"
            f"  - Accel: {res['acc_x']:.4f}\n\n"
            f"SCENE:\n"
            f"  - Bending: {res['checks'].get('is_bending', False)}\n"
            f"  - Vehicle in Front: {res['checks'].get('vehicle_in_front', False)}\n\n"
            f"PYREASON LOGS:\n{'-'*45}\n"
            f"{pformat(interp, indent=1, width=45)}"
        )
        
        # Use a small font to prevent overflow in the single box
        ax_txt.text(0.05, 0.95, log_text, fontsize=7, family='monospace', verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        self.fig.tight_layout()
        self.fig.canvas.draw()

# ============================== 5. UTILITIES ==============================

def get_formatted_interpretation(interpretation):
    res = {}
    for pred, atoms in interpretation.get_dict().items():
        for atom, timesteps in atoms.items():
            for t, bounds in timesteps.items():
                if t not in res: res[t] = {}
                if atom not in res[t]: res[t][atom] = {}
                res[t][atom][pred] = (bounds[0], bounds[1])
    return res

# ============================== 6. MAIN LOOP ==============================

def process_data():
    global CURRENT_SPEED
    all_results = []
    
    for date_folder in sorted(os.listdir(DATA_ROOT)):
        date_path = os.path.join(DATA_ROOT, date_folder)
        if not os.path.isdir(date_path): continue
        
        json_file = os.path.join(date_path, "symbolic_captions.json")
        csv_file = os.path.join(date_path, "vehicle_state.csv")
        if not (os.path.exists(json_file) and os.path.exists(csv_file)): continue

        df_state = pd.read_csv(csv_file)
        with open(json_file, 'r') as f: data = json.load(f)

        print(f"⌛ Processing {date_folder}...")

        for cap in data.get("captions", []):
            checks = cap["symbolic_checks"]
            filename = os.path.basename(cap["image_path"])
            row = df_state[df_state['img_path'].str.contains(filename, na=False)]
            if row.empty: continue
            
            # --- MANDATORY: GET SPEED FROM vehicle_state.csv ---
            acc_x = row.iloc[0]['acc_x']
            if 'speed' in row.columns:
                speed = row.iloc[0]['speed'] * 3.6  # m/s to km/h conversion
            else:
                # Fallback to calculating from velocity components if 'speed' column missing
                vx, vy = row.iloc[0]['speed_kmh'], row.iloc[0]['speed_kmh']
                speed = (vx**2 + vy**2)**0.5 * 3.6
            
            CURRENT_SPEED = speed
            
            ped_present = any([checks.get("pedestrian_on_road"), checks.get("pedestrian_crossing")])
            veh_in_front = checks.get("vehicle_in_front", False)

            if not (ped_present or veh_in_front): continue

            initialize_engine()

            # --- FACTS ---
            pr.add_fact(pr.Fact('vehicle(v_0) : [1,1]', 'v0_type'))
            pr.add_fact(pr.Fact('ego_vehicle(v_0) : [1,1]', 'v0_ego'))
            pr.add_fact(pr.Fact('road(r_0) : [1,1]', 'r0_type'))
            pr.add_fact(pr.Fact('is_on_v(r_0, v_0) : [1,1]', 'v0_on_road'))
            
            is_bending = checks.get("is_bending", False)
            pr.add_fact(pr.Fact(f'is_bending(r_0) : [{"1,1" if is_bending else "0,0"}]', 'bending'))
            pr.add_fact(pr.Fact(f'not_bending(r_0) : [{"0,0" if is_bending else "1,1"}]', 'not_bending'))
            
            if ped_present:
                pr.add_fact(pr.Fact('pedestrian(p_0) : [1,1]', 'p0_type'))
                pr.add_fact(pr.Fact('is_on(r_0, v_0) : [1,1]', 'v0_on'))
                pr.add_fact(pr.Fact('is_on(r_0, p_0) : [1,1]', 'p0_on'))
                pr.add_fact(pr.Fact('is_on_p(r_0, p_0) : [1,1]', 'p0_on_r124'))
                pr.add_fact(pr.Fact(f'crossing(r_0, p_0) : [{"1,1" if checks.get("pedestrian_crossing") else "0,0"}]', 'p0_cross'))
                pr.add_fact(pr.Fact(f'not_decelerating(v_0) : [{"0,0" if acc_x < 0 else "1,1"}]', 'decel'))

            pr.add_fact(pr.Fact(f'poor_visibility(v_0) : [{"1,1" if checks.get("poor_visibility") else "0,0"}]', 'vis'))
            pr.add_fact(pr.Fact(f'not_poor_visibility(v_0) : [{"0,0" if checks.get("poor_visibility") else "1,1"}]', 'nvis'))
            pr.add_fact(pr.Fact(f'dry_road(v_0) : [{"1,1" if checks.get("dry_road") else "0,0"}]', 'dry'))
            pr.add_fact(pr.Fact(f'wet_road(v_0) : [{"1,1" if checks.get("wet_road") else "0,0"}]', 'wet'))

            if veh_in_front:
                pr.add_fact(pr.Fact('other_vehicle(v_1) : [1,1]', 'v1_type'))
                pr.add_fact(pr.Fact('front_of(v_1, v_0) : [1,1]', 'v1_front'))

            interpretation = pr.reason(timesteps=1)
            
            all_results.append({
                'img_path': os.path.join(date_path, "images", filename),
                'interpretation': get_formatted_interpretation(interpretation),
                'acc_x': acc_x,
                'speed': speed,
                'checks': checks
            })

    if all_results:
        InteractiveBrowser(all_results)
    else:
        print("No scenario-relevant data found.")

if __name__ == "__main__":
    process_data()