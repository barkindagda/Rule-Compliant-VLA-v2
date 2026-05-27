import os
import json
import random
import pandas as pd
from tqdm import tqdm
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

# =================================================
# Compatibility shim for VideoLLaMA3 remote code
# =================================================
try:
    from transformers.image_utils import VideoInput  # type: ignore
except Exception:
    class VideoInput:
        def __init__(self, *args, **kwargs):
            self.data = args

    try:
        import transformers.image_utils as _image_utils  # type: ignore
        setattr(_image_utils, "VideoInput", VideoInput)
    except Exception:
        pass

# ================= CONFIGURATION =================

DATA_ROOT = os.path.expanduser("~/Barkin/VLA_project/CARLA_Data/collected_data")
DOCKER_PREFIX = "/workspace/CARLA_Data/collected_data"

OUTPUT_JSON = "./qwen_vla.json"

MIN_SPEED_THRESHOLD = 1.0
ACTION_TOKEN_PLACEHOLDER = "<ACT_TOKEN>"

VLM_MODEL_NAME = "DAMO-NLP-SG/VideoLLaMA3-2B-Image"
MAX_NEW_TOKENS = 600

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= VLM INIT =================

processor = AutoProcessor.from_pretrained(
    VLM_MODEL_NAME,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    VLM_MODEL_NAME,
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.float16
)
model.eval()

# ================= HELPER FUNCTIONS =================

def estimate_road_curvature(row):
    """Multi-tier curvature estimation (waypoints → gyro → steering)."""

    # ---- Tier 1: Waypoints ----
    wp_keys = ["loc_x", "loc_y", "wp1_x", "wp1_y", "wp2_x", "wp2_y"]
    if all(k in row for k in wp_keys):
        try:
            x0, y0 = row["loc_x"], row["loc_y"]
            x1, y1 = row["wp1_x"], row["wp1_y"]
            x2, y2 = row["wp2_x"], row["wp2_y"]

            dx1, dy1 = x1 - x0, y1 - y0
            dx2, dy2 = x2 - x1, y2 - y1
            cross = (dx1 * dy2) - (dy1 * dx2)

            if abs(cross) < 0.1:
                return "approximately straight"
            return "curving left" if cross > 0 else "curving right"
        except Exception:
            pass

    # ---- Tier 2: Gyro-based ----
    if "gyro_z" in row and "speed_kmh" in row:
        speed_ms = row["speed_kmh"] / 3.6
        yaw_rate = row.get("gyro_z", 0.0)

        if abs(speed_ms) > 0.5:
            curvature = yaw_rate / speed_ms
            if abs(curvature) < 0.01:
                return "approximately straight"
            return "curving left" if curvature > 0 else "curving right"

    # ---- Tier 3: Steering heuristic ----
    steer = row.get("steer", 0.0)
    if abs(steer) < 0.02:
        return "approximately straight"
    return "curving right" if steer > 0 else "curving left"


def generate_engineered_physics_cot(row):
    speed = row["speed_kmh"]
    acc_x = row.get("acc_x", 0.0)
    acc_y = row.get("acc_y", 0.0)
    maneuver = row.get("road_manuevuer", "LANEFOLLOW")

    if acc_x > 0.5:
        lon_desc = "the vehicle is accelerating forward"
    elif acc_x < -0.5:
        lon_desc = "the vehicle is decelerating due to braking"
    else:
        lon_desc = "the vehicle is maintaining a steady longitudinal speed"

    lat_desc = (
        f"noticeable lateral acceleration ({acc_y:.2f} m/s²) indicates active turning"
        if abs(acc_y) > 0.5
        else "low lateral acceleration indicates stable motion"
    )

    curvature_desc = estimate_road_curvature(row)

    return (
        f"From a vehicle dynamics perspective, the vehicle is traveling at "
        f"{speed:.1f} km/h, and {lon_desc}. {lat_desc}. The estimated road geometry "
        f"ahead is {curvature_desc}. The current navigation command is "
        f"'{maneuver}', which constrains the intended trajectory. Smooth control "
        f"inputs are required to maintain safety, comfort, and lane accuracy."
    )


def interpret_gt_action(row):
    throttle = row["throttle"]
    brake = row["brake"]
    steer = row["steer"]

    # Longitudinal action
    if brake > 0 and throttle == 0:
        lon = "I am applying the brakes to reduce speed in a controlled manner"
    elif throttle > 0 and brake == 0:
        lon = "I am maintaining a steady throttle to sustain forward motion"
    elif throttle == 0 and brake == 0:
        lon = "I am neither accelerating nor braking, allowing the vehicle to coast"
    else:
        lon = "I am carefully balancing throttle and braking to stabilize speed"

    # Lateral action
    if abs(steer) < 0.02:
        lat = "I will keep the steering wheel centered to maintain lane position"
    elif steer > 0:
        lat = "I am steering right to follow the road curvature"
    else:
        lat = "I am steering left to follow the road curvature"

    return f"{lon}. {lat}."


def run_vlm(image, physics_cot, gt_action_text):
    system_prompt = (
        "You are an autonomous driving reasoning narrator. "
        "You MUST NOT choose or modify the driving action. "
        "Your role is to explain why the given ground-truth action is appropriate, "
        "based on visual observations and vehicle dynamics."
    )

    user_prompt = f"""
<image>

ENGINEERED PHYSICS ANALYSIS:
{physics_cot}

GROUND-TRUTH ACTION (ALREADY EXECUTED):
{gt_action_text}

Tasks:
1. Describe the driving scene visually, including traffic lights, road users,
   road layout, and important environmental features.
2. Inline scene flags in this format:

[Scene Flags]
Hazard: true/false
PedestrianInCrossing: true/false
Visibility: <estimated meters>
TrafficLight: none / red / yellow / green

3. Produce a coherent explanation connecting perception, physics,
   and why the given action is appropriate.

Do NOT mention numeric control values.
Do NOT introduce new actions.
"""

    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    text_prompt = processor.apply_chat_template(
        conversation, add_generation_prompt=True
    )

    inputs = processor(
        text=text_prompt,
        images=[image],
        return_tensors="pt"
    )

    model_dtype = next(model.parameters()).dtype
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to(DEVICE, dtype=model_dtype if v.is_floating_point() else None)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False
        )

    return processor.batch_decode(output_ids, skip_special_tokens=True)[0]


# ================= DATASET GENERATION =================

def find_sequences(root):
    seqs = []
    for d, dirs, files in os.walk(root):
        if "vehicle_state.csv" in files and "images" in dirs:
            seqs.append(d)
            dirs[:] = []
    return sorted(seqs)


def create_dataset():
    sequences = find_sequences(DATA_ROOT)
    print(f"Found {len(sequences)} sequences")

    # Initialize output file
    with open(OUTPUT_JSON, "w") as f:
        json.dump([], f)

    for seq in sequences:
        csv_path = os.path.join(seq, "vehicle_state.csv")
        try:
            df = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            continue

        df.columns = df.columns.str.strip()
        session_suffix = seq[seq.find("Town"):] if "Town" in seq else os.path.basename(seq)

        for _, row in tqdm(df.iterrows(), total=len(df), desc=session_suffix):
            if row["speed_kmh"] < MIN_SPEED_THRESHOLD:
                continue

            img_rel = row["img_path"].replace("\\", "/")
            img_abs = os.path.join(seq, img_rel)
            if not os.path.exists(img_abs):
                continue

            image = Image.open(img_abs).convert("RGB").resize((1028, 1028))

            physics_cot = generate_engineered_physics_cot(row)
            gt_action_text = interpret_gt_action(row)
            vlm_text = run_vlm(image, physics_cot, gt_action_text)

            docker_img_path = os.path.join(
                DOCKER_PREFIX, session_suffix, img_rel
            ).replace("\\", "/")

            sample = {
                "image": docker_img_path,
                "action_labels": [
                    float(row["throttle"]),
                    float(row["steer"])
                ],
                "conversations": [
                    {
                        "from": "human",
                        "value": "<image>\nE You are an autonomous driving agent explain the driving behavior using scene understanding and vehicle dynamics."
                    },
                    {
                        "from": "gpt",
                        "value": f"<text>\n{vlm_text}\n</text>\n<action> {ACTION_TOKEN_PLACEHOLDER} </action>"
                    }
                ]
            }

            # Append directly to disk
            with open(OUTPUT_JSON, "r+") as f:
                data = json.load(f)
                data.append(sample)
                f.seek(0)
                json.dump(data, f, indent=2)

    print(f"Dataset generation complete → {OUTPUT_JSON}")


if __name__ == "__main__":
    create_dataset()
