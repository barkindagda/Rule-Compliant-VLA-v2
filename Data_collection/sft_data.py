import os
import json
import glob
import pandas as pd
from typing import Dict, Any, List

class CarlCaptionGenerator:
    def __init__(self, data_root: str, keep_k_stop_frames: int = 10):
        self.data_root = data_root
        self.docker_prefix = "/workspace/CARLA_Data/collected_data"
        
        # Filtering config
        self.keep_k_stop_frames = keep_k_stop_frames
        self.target_towns_for_filter = ["Town01", "Town02", "Town03", "Town04", "Town05"]

    def estimate_curvature(self, row: pd.Series) -> str:
        if 'wp1_x' in row and 'wp2_x' in row and 'wp3_x' in row and pd.notna(row['wp1_x']):
            dx1 = row['wp2_x'] - row['wp1_x']
            dy1 = row['wp2_y'] - row['wp1_y']
            dx2 = row['wp3_x'] - row['wp2_x']
            dy2 = row['wp3_y'] - row['wp2_y']
            cross_product = (dx1 * dy2) - (dy1 * dx2)
            
            if cross_product > 0.5: return "The navigator's waypoints project a path curving to the right."
            elif cross_product < -0.5: return "The navigator's waypoints project a path curving to the left."
            else: return "The projected path ahead is straight."
        else:
            gyro_z = row.get('gyro_z', 0.0)
            if gyro_z > 0.05: return "I am detecting a rightward curve based on current trajectory."
            elif gyro_z < -0.05: return "I am detecting a leftward curve based on current trajectory."
            else: return "The current trajectory is straight."

    def describe_environment(self, symbolic_data: Dict[str, bool], row: pd.Series, dist_to_ped: float, light_state: str, has_ped_tracking: bool) -> str:
        descriptions = []
        
        if symbolic_data.get('is_collision'): descriptions.append("CRITICAL: The vehicle has collided with an object.")
        if symbolic_data.get('dry_road'): descriptions.append("The road surface appears dry.")
        elif symbolic_data.get('wet_road'): descriptions.append("The road surface is wet.")
        elif symbolic_data.get('ice_road'): descriptions.append("There is ice present on the road surface.")
        if symbolic_data.get('poor_visibility'): descriptions.append("Visibility is currently poor.")
            
        if 'weather_desc' in row and pd.notna(row['weather_desc']) and not str(row['weather_desc']).startswith("WeatherParameters"):
            descriptions.append(f"The weather is {row['weather_desc'].lower()}.")

        if light_state.lower() not in ['none', 'nan', 'unknown']:
            descriptions.append(f"The upcoming traffic light is {light_state}.")

        # Handle Generic Vehicles / Obstacles
        obstacles = []
        if symbolic_data.get('large_vehicle_in_front'): obstacles.append("a large vehicle")
        elif symbolic_data.get('small_vehicle_in_front'): obstacles.append("a small vehicle")
        elif symbolic_data.get('vehicle_in_front'): obstacles.append("a vehicle")
        if symbolic_data.get('motorcycle_in_front'): obstacles.append("a motorcycle")
        if symbolic_data.get('cyclist_on_road'): obstacles.append("a cyclist")
        if symbolic_data.get('motorcyclist_on_road'): obstacles.append("a motorcyclist")
        if symbolic_data.get('horse_rider_on_road'): obstacles.append("a horse rider")

        if obstacles:
            descriptions.append(f"I detect {', '.join(list(set(obstacles)))} in the path ahead.")
        elif not symbolic_data.get('is_collision'):
            descriptions.append("The path ahead is clear of immediate vehicles.")

        # Handle Pedestrian Logic Strict Constraints
        if has_ped_tracking:
            if pd.isna(dist_to_ped):
                descriptions.append("The pedestrian is no longer present in the scene.")
            elif dist_to_ped < 30.0:
                context = "pedestrian"
                if symbolic_data.get('pedestrian_crossing'): context = "pedestrian crossing the road"
                elif symbolic_data.get('pedestrian_on_junction'): context = "pedestrian at the junction"
                elif symbolic_data.get('child_on_road'): context = "child"
                descriptions.append(f"The {context} is {dist_to_ped:.1f} meters ahead.")

        return " ".join(descriptions)

    def interpret_action(self, row: pd.Series) -> str:
        steer, throttle, brake = row.get('steer', 0.0), row.get('throttle', 0.0), row.get('brake', 0.0)
        
        if steer < -0.1: steer_desc = "turning the steering wheel to the Left"
        elif steer < -0.02: steer_desc = "making a slight Left adjustment to the steering"
        elif steer > 0.1: steer_desc = "turning the steering wheel to the Right"
        elif steer > 0.02: steer_desc = "making a slight Right adjustment to the steering"
        else: steer_desc = "keeping the steering wheel straight"

        if brake > 0.1: pedal_desc = "I will apply the brakes."
        elif throttle > 0.5: pedal_desc = "I will apply heavy throttle."
        elif throttle > 0.1: pedal_desc = "I will apply gentle throttle."
        else: pedal_desc = "I will coast without significant pedal input."

        return f"{pedal_desc} Simultaneously, I must prioritize {steer_desc} to safely track the desired path."

    def generate_conversation(self, row: pd.Series, symbolic_data: Dict[str, bool]) -> List[Dict[str, str]]:
        speed = round(float(row.get('speed_kmh', 0.0)), 2)
        acc_x = round(float(row.get('acc_x', 0.0)), 2)
        acc_y = round(float(row.get('acc_y', 0.0)), 2)
        command = row.get('road_manuevuer', 'LANEFOLLOW')
        light_state = str(row.get('traffic_light_state', 'None'))
        
        try: speed_limit = float(row.get('speed_limit', 30.0))
        except ValueError: speed_limit = 30.0
            
        has_ped_tracking = 'dist_to_ped' in row
        try: dist_to_ped = float(row.get('dist_to_ped', float('nan')))
        except ValueError: dist_to_ped = float('nan')

        # Dynamically build the telemetry block
        telemetry_lines = [
            f"- Speed: {speed:.2f} km/h (Limit: {speed_limit:.1f} km/h)",
            f"- Acceleration Vector: (x={acc_x:.2f}, y={acc_y:.2f})",
            f"- Navigator Command: \"{command}\"",
            f"- Traffic Light: {light_state}"
        ]
        
        if has_ped_tracking:
            if pd.notna(dist_to_ped) and dist_to_ped < 30.0:
                telemetry_lines.append(f"- Distance to Pedestrian: {dist_to_ped:.1f} m")
            elif pd.isna(dist_to_ped):
                telemetry_lines.append("- Distance to Pedestrian: None (Cleared)")

        telemetry_block = "\n".join(telemetry_lines)

        human_prompt = (
            "<image>\n"
            "You are an autonomous driving agent. You should consider the driving scene and the provided "
            "current vehicle state information and decide on the throttle and steering values which will "
            "provide safe, efficient and comfortable driving trajectory for the passenger on board and "
            "for the other road users.\n\n"
            "**Vehicle Telemetry & Environment:**\n"
            f"{telemetry_block}\n\n"
            "**Control Guidelines:**\n"
            "- Steering: 0 to 1 is Right Turn, 0 to -1 is Left Turn.\n"
            "- Throttle: 0 (Neutral) to 1 (Full).\n"
            "Analyze the Perception, Physics, and Geometry to determine the Reaction."
        )

        perception = self.describe_environment(symbolic_data, row, dist_to_ped, light_state, has_ped_tracking)
        
        analysis_parts = [f"Analyzing the vehicle state, the high-level command is to '{command}'.", self.estimate_curvature(row)]
        
        if speed > speed_limit + 2: analysis_parts.append(f"We are exceeding the speed limit of {speed_limit:.1f} km/h and must decelerate.")
        elif speed < 1.0: analysis_parts.append("We are currently stationary or moving very slowly.")
        elif speed < speed_limit - 5: analysis_parts.append(f"We are traveling at {speed:.1f} km/h, below the {speed_limit:.1f} km/h limit, with room to safely accelerate if clear.")
        else: analysis_parts.append(f"We are traveling at an optimal speed near the {speed_limit:.1f} km/h limit.")
            
        if abs(acc_y) > 1.0: analysis_parts.append(f"I am detecting lateral G-forces ({acc_y:.2f}), confirming dynamic turning.")
        if light_state.lower() == 'red': analysis_parts.append("CRITICAL: The traffic light is Red. We must prepare to come to a complete stop.")
        elif light_state.lower() == 'yellow': analysis_parts.append("The traffic light is Yellow. We should prepare to stop if safely possible.")

        # Pedestrian Analysis bounded strictly by < 30m
        if has_ped_tracking and pd.notna(dist_to_ped) and dist_to_ped < 30.0:
            if dist_to_ped < 15.0: 
                analysis_parts.append(f"CRITICAL: The pedestrian is very close ({dist_to_ped:.1f}m ahead). We must prioritize braking to ensure safety.")
            else: 
                analysis_parts.append(f"The pedestrian is {dist_to_ped:.1f}m ahead. We should moderate speed and maintain readiness to stop.")

        gpt_response = (
            "<text>\n"
            f"**Perception:** {perception}\n\n"
            f"**Analysis:** {' '.join(analysis_parts)}\n\n"
            f"**Reaction:** {self.interpret_action(row)}\n"
            "</text>\n"
            "<action> <ACT_TOKEN> </action>"
        )

        return [{"from": "human", "value": human_prompt}, {"from": "gpt", "value": gpt_response}]

    def load_symbolic_captions(self, json_path: str) -> Dict[str, Dict[str, bool]]:
        symbolic_dict = {}
        if not os.path.exists(json_path): return symbolic_dict
        with open(json_path, 'r') as f:
            try:
                data = json.load(f)
                if isinstance(data, dict):
                    if "image_path" in data and "symbolic_checks" in data: data = [data]
                for entry in data:
                    if "image_path" in entry:
                        symbolic_dict[os.path.basename(entry["image_path"])] = entry.get("symbolic_checks", {})
            except Exception as e: print(f"Error reading {json_path}: {e}")
        return symbolic_dict

    def process_dataset(self, output_file_path: str):
        town_folders = glob.glob(os.path.join(self.data_root, 'Town*'))
        all_vla_data = []
        total_dropped = 0

        for town_path in town_folders:
            town_name = os.path.basename(town_path)
            session_folders = glob.glob(os.path.join(town_path, '*'))
            
            for session_path in session_folders:
                if not os.path.isdir(session_path): continue
                    
                session_name = os.path.basename(session_path)
                csv_path = os.path.join(session_path, 'vehicle_state.csv')
                json_path = os.path.join(session_path, 'symbolic_captions.json')
                
                if not os.path.exists(csv_path): continue
                print(f"Processing: {town_name} / {session_name}")
                
                try:
                    df = pd.read_csv(csv_path)
                except pd.errors.EmptyDataError:
                    print(f"  -> WARNING: {csv_path} is empty. Skipping this session.")
                    continue
                except Exception as e:
                    print(f"  -> ERROR reading {csv_path}: {e}. Skipping this session.")
                    continue
                
                if town_name in self.target_towns_for_filter and 'speed_kmh' in df.columns:
                    df = df.sort_values('frame_id').reset_index(drop=True)
                    is_stopped = df['speed_kmh'] < 0.5
                    
                    block_ids = (is_stopped != is_stopped.shift()).cumsum()
                    keep_mask = pd.Series(True, index=df.index)
                    
                    for block_id, group in df.groupby(block_ids):
                        if is_stopped[group.index[0]]: 
                            if len(group) > (self.keep_k_stop_frames * 2):
                                middle_indices = group.index[self.keep_k_stop_frames : -self.keep_k_stop_frames]
                                keep_mask.loc[middle_indices] = False
                    
                    dropped_count = (~keep_mask).sum()
                    total_dropped += dropped_count
                    df = df[keep_mask]

                symbolic_dict = self.load_symbolic_captions(json_path)
                
                for _, row in df.iterrows():
                    raw_img_path = str(row['img_path']).replace('\\', '/')
                    img_filename = os.path.basename(raw_img_path)
                    
                    all_vla_data.append({
                        "image": f"{self.docker_prefix}/{town_name}/{session_name}/{raw_img_path}",
                        "action_labels": [float(row.get('throttle', 0.0)), float(row.get('steer', 0.0))],
                        "conversations": self.generate_conversation(row, symbolic_dict.get(img_filename, {}))
                    })

        os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
        
        with open(output_file_path, 'w') as f:
            json.dump(all_vla_data, f, indent=2)
            
        print(f"\nProcessing complete!")
        print(f"Generated {len(all_vla_data)} high-quality VLA training samples.")
        print(f"Deterministically dropped {total_dropped} stagnant frames from temporal dead-zones.")
        print(f"Output saved to: {output_file_path}")
if __name__ == "__main__":
    # --- HARDCODED PATHS AND SETTINGS ---
    LOCAL_DATA_ROOT = "/home/cavlab/Barkin/VLA_project/CARLA_Data/collected_data"
    
    # Specify exactly where you want the final JSON to be saved and what it should be called.
    OUTPUT_FILE_PATH = "/home/cavlab/Barkin/VLA_project/Qwen3VL/qwen-vl-finetune/qwenvl/train/data_files/qwen_vla_dataset_v2.json"
    
    # keep_k_stop_frames defaults to 10. At 20 FPS, this keeps the first 0.5s and last 0.5s of every stop.
    KEEP_K_STOP_FRAMES = 10
    # ------------------------------------

    generator = CarlCaptionGenerator(data_root=LOCAL_DATA_ROOT, keep_k_stop_frames=KEEP_K_STOP_FRAMES)
    generator.process_dataset(output_file_path=OUTPUT_FILE_PATH)