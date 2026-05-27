import os
import json
import torch
from PIL import Image
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration
from typing import Dict, List, Optional, Tuple
import traceback


# ============================================================
#  FOLDER STRUCTURE EXPECTED
#
#  collected_data/
#  ├── Town01/
#  │   ├── 2025_12_08_09_13_45/
#  │   │   ├── images/               ← images processed here
#  │   │   └── symbolic_captions.json  ← output written here
#  │   ├── 2025_12_08_09_17_16/
#  │   ...
#  ├── Town02/
#  ...
# ============================================================

# ============================================================
#  TUNING
#
#  The 7B model weights occupy ~13.5 GB on your GPU, leaving
#  only ~2 GB for activations and KV cache.
#
#  BATCH_SIZE=2 is safe. If you still get OOM set it to 1.
#  IMAGE_SIZE=384 keeps the visual token count manageable.
# ============================================================
BATCH_SIZE = 4
IMAGE_SIZE = 256

# ============================================================
#  ▶  SET THIS TO RESUME FROM A SPECIFIC TOWN
#     e.g. "Town02" will skip Town01 and start from Town02.
#     Set to None to process all towns from the beginning.
# ============================================================
START_FROM_TOWN: Optional[str] = "Town02"


SYSTEM_PROMPT = """You are analyzing a dashcam image from an autonomous vehicle \
(ego-vehicle) driving in a CARLA simulation environment. \
You must output a valid JSON object containing EXACTLY these keys — \
no extra keys, no comments inside the JSON, no markdown formatting around it, \
no scene description:

{
  "vehicle_in_front": <true | false>,
  "poor_visibility": <true | false>,
  "ice_road": <true | false>,
  "wet_road": <true | false>,
  "dry_road": <true | false>,
  "large_vehicle_in_front": <true | false>,
  "small_vehicle_in_front": <true | false>,
  "motorcycle_in_front": <true | false>,
  "is_bending": <true | false>,
  "pedestrian_on_road": <true | false>,
  "child_on_road": <true | false>,
  "cyclist_on_road": <true | false>,
  "motorcyclist_on_road": <true | false>,
  "horse_rider_on_road": <true | false>
}

Definitions — read carefully before answering:

- vehicle_in_front: true if any vehicle is visible and directly ahead of the \
ego-vehicle in the same lane or on a potential collision path. Otherwise false.

- poor_visibility: true if visibility is significantly reduced due to fog, heavy rain, \
darkness, glare, dust, or any other obstruction. Otherwise false.

- ice_road: true if the road surface appears icy, frozen, or shows ice patches. \
Otherwise false.

- wet_road: true if the road surface appears wet, damp, or shows water reflections \
or puddles, but is not icy. Otherwise false.

- dry_road: true if the road surface appears completely dry with no moisture or ice. \
Otherwise false.

- large_vehicle_in_front: true only if vehicle_in_front is true AND the vehicle ahead \
is a large vehicle such as a truck, bus, van, or heavy goods vehicle. Otherwise false.

- small_vehicle_in_front: true only if vehicle_in_front is true AND the vehicle ahead \
is a small or compact car, sedan, or hatchback. Otherwise false.

- motorcycle_in_front: true only if vehicle_in_front is true AND the vehicle directly \
ahead is a motorcycle or scooter. Otherwise false.

- is_bending: true if the road ahead visibly curves, bends, or turns in either \
direction. false if the road ahead appears straight.

- pedestrian_on_road: true if any adult pedestrian is visible walking on, crossing, \
or standing immediately adjacent to the road. Otherwise false.

- child_on_road: true if a child (visibly smaller stature, school-age or younger) \
is visible on or near the road. Otherwise false.

- cyclist_on_road: true if a person riding a bicycle is visible on or near the road. \
Otherwise false. Note: this is independent of vehicle_in_front.

- motorcyclist_on_road: true if a motorcyclist is visible anywhere on or near the road \
as a road user. Otherwise false. Note: this is independent of motorcycle_in_front — \
both can be true simultaneously if a motorcycle is also the front vehicle.

- horse_rider_on_road: true if a person on horseback is visible on or near the road. \
Otherwise false.

Consistency rules you must strictly follow:

1. Road surface — ice_road, wet_road, and dry_road are mutually exclusive. \
Exactly one must be true and the other two must be false.

2. Front vehicle type — large_vehicle_in_front, small_vehicle_in_front, and \
motorcycle_in_front are mutually exclusive. At most one can be true.

3. Front vehicle dependency — If vehicle_in_front is false, then \
large_vehicle_in_front, small_vehicle_in_front, and motorcycle_in_front \
must all be false.

4. Road geometry — is_bending reflects the road ahead only. Ignore minor lane \
markings or slight camber; only mark true for a clearly visible curve or bend.

5. Road users are independent of front vehicle — motorcyclist_on_road and \
cyclist_on_road refer to road users anywhere in the scene, not just the vehicle \
directly ahead. They can be true even if vehicle_in_front is false.

6. Child vs pedestrian — If child_on_road is true, pedestrian_on_road must also \
be true, since a child is a pedestrian.
"""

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
    "pedestrian_on_road",
    "child_on_road",
    "cyclist_on_road",
    "motorcyclist_on_road",
    "horse_rider_on_road",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ============================================================
#  Helpers
# ============================================================

def find_session_folders(root: str, start_from_town: Optional[str] = None) -> List[str]:
    """
    Returns all session folders under root/TownXX/session/images/.
    If start_from_town is set (e.g. "Town02"), all towns that sort
    before it are skipped entirely.
    """
    sessions = []

    # Normalise to lowercase for comparison so "town02" == "Town02"
    start_lower = start_from_town.strip().lower() if start_from_town else None

    all_towns = sorted(os.listdir(root))

    for town in all_towns:
        town_path = os.path.join(root, town)
        if not os.path.isdir(town_path) or not town.startswith("Town"):
            continue

        # Skip towns that come before start_from_town
        if start_lower and town.lower() < start_lower:
            print(f"[Runner] Skipping {town} (before {start_from_town})")
            continue

        for session in sorted(os.listdir(town_path)):
            session_path = os.path.join(town_path, session)
            images_path  = os.path.join(session_path, "images")
            if os.path.isdir(session_path) and os.path.isdir(images_path):
                sessions.append(session_path)

    return sessions


def get_image_paths(session_folder: str) -> List[str]:
    images_dir = os.path.join(session_folder, "images")
    return [
        os.path.join(images_dir, f)
        for f in sorted(os.listdir(images_dir))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]


def load_image(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img.thumbnail((IMAGE_SIZE, IMAGE_SIZE), resample=Image.BILINEAR)
    return img


def build_conversation(image: Image.Image) -> List[Dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": "Analyze the image and return the JSON."},
        ]},
    ]


def parse_response(text: str) -> Dict:
    clean = text.replace("```json", "").replace("```", "").strip()
    start = clean.find("{")
    end   = clean.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in VLM output.\nRaw output:\n{text}")

    data = json.loads(clean[start:end + 1])

    missing = [k for k in SYMBOLIC_KEYS if k not in data]
    if missing:
        raise ValueError(f"VLM response missing keys: {missing}\nRaw output:\n{text}")

    validated = {}
    for key in SYMBOLIC_KEYS:
        raw = data[key]
        if isinstance(raw, bool):
            validated[key] = raw
        elif isinstance(raw, str):
            validated[key] = raw.strip().lower() == "true"
        else:
            validated[key] = bool(raw)

    return validated


def append_batch_to_log(log_file: str, entries: List[Tuple[str, Dict]]):
    if os.path.isfile(log_file):
        with open(log_file, "r") as f:
            log_data = json.load(f)
    else:
        log_data = {"captions": []}

    for image_path, symbolic_checks in entries:
        log_data["captions"].append({
            "image_path":      image_path,
            "symbolic_checks": symbolic_checks,
        })

    tmp = log_file + ".tmp"
    with open(tmp, "w") as f:
        json.dump(log_data, f, indent=2)
    os.replace(tmp, log_file)


def free_gpu_memory():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


# ============================================================
#  Main Runner
# ============================================================

def run(
    collected_data_root: str,
    model_name: str,
    start_from_town: Optional[str] = START_FROM_TOWN,
    batch_size: int = BATCH_SIZE,
    max_new_tokens: int = 256,
    verbose: bool = False,
):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    dtype  = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Runner] Device: {device} | dtype: {dtype} | batch_size: {batch_size}")
    if start_from_town:
        print(f"[Runner] Resuming from: {start_from_town}")

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    print(f"[Runner] Loading model '{model_name}'...")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map="auto",
            dtype=dtype,
            attn_implementation="flash_attention_2",
        )
        print("[Runner] Flash Attention 2 enabled.")
    except Exception as e:
        print(f"[Runner] Flash Attention 2 unavailable ({e}). Using default attention.")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map="auto",
            dtype=dtype,
        )

    model.eval()

    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved  = torch.cuda.memory_reserved()  / 1024**3
    total     = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[Runner] GPU memory after model load: "
          f"{allocated:.1f} GB allocated | {reserved:.1f} GB reserved | {total:.1f} GB total")
    print(f"[Runner] Free for activations: ~{total - reserved:.1f} GB\n")

    sessions = find_session_folders(collected_data_root, start_from_town)
    print(f"[Runner] Found {len(sessions)} session(s) to process.\n")

    total_images   = 0
    total_failures = 0

    pad_token_id = (
        processor.tokenizer.pad_token_id
        if processor.tokenizer.pad_token_id is not None
        else processor.tokenizer.eos_token_id
    )

    for session_path in sessions:
        image_paths = get_image_paths(session_path)
        log_file    = os.path.join(session_path, "symbolic_captions.json")

        already_done = set()
        if os.path.isfile(log_file):
            with open(log_file, "r") as f:
                existing = json.load(f)
            already_done = {entry["image_path"] for entry in existing.get("captions", [])}

        pending = [p for p in image_paths if p not in already_done]

        print(f"[Session] {session_path}")
        print(f"          {len(image_paths)} image(s) | "
              f"{len(already_done)} done | {len(pending)} pending")

        for batch_start in range(0, len(pending), batch_size):
            batch_paths = pending[batch_start:batch_start + batch_size]

            batch_images = []
            valid_paths  = []
            for img_path in batch_paths:
                try:
                    batch_images.append(load_image(img_path))
                    valid_paths.append(img_path)
                except Exception as e:
                    print(f"  [SKIP] Cannot open {img_path}: {e}")
                    total_failures += 1

            if not batch_images:
                continue

            texts = [
                processor.apply_chat_template(
                    build_conversation(img),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for img in batch_images
            ]

            inputs = processor(
                text=texts,
                images=batch_images,
                return_tensors="pt",
                padding=True,
            )
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device)

            if verbose:
                names = [os.path.basename(p) for p in valid_paths]
                print(f"  [Batch {batch_start // batch_size + 1}] {names}")

            try:
                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_token_id,
                    )

                input_len = inputs["input_ids"].shape[1]
                decoded   = processor.batch_decode(
                    output_ids[:, input_len:], skip_special_tokens=True
                )

                batch_entries = []
                for img_path, text in zip(valid_paths, decoded):
                    try:
                        symbolic_checks = parse_response(text)
                        batch_entries.append((img_path, symbolic_checks))
                        total_images += 1
                    except (ValueError, json.JSONDecodeError) as e:
                        print(f"  [ERROR] Parse failed for {img_path}:\n  {e}")
                        total_failures += 1

                if batch_entries:
                    append_batch_to_log(log_file, batch_entries)

            except torch.cuda.OutOfMemoryError:
                print(f"  [OOM] Batch OOM — retrying images one by one...")
                free_gpu_memory()

                for img_path, image in zip(valid_paths, batch_images):
                    try:
                        text = processor.apply_chat_template(
                            build_conversation(image),
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        single_input = processor(
                            text=[text],
                            images=[image],
                            return_tensors="pt",
                            padding=True,
                        )
                        for k, v in single_input.items():
                            if isinstance(v, torch.Tensor):
                                single_input[k] = v.to(device)

                        with torch.no_grad():
                            out = model.generate(
                                **single_input,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                pad_token_id=pad_token_id,
                            )

                        input_len = single_input["input_ids"].shape[1]
                        result    = processor.batch_decode(
                            out[:, input_len:], skip_special_tokens=True
                        )[0]

                        symbolic_checks = parse_response(result)
                        append_batch_to_log(log_file, [(img_path, symbolic_checks)])
                        total_images += 1

                    except Exception:
                        print(f"  [ERROR] Single-image fallback failed for {img_path}:\n"
                              f"  {traceback.format_exc()}")
                        total_failures += 1
                    finally:
                        free_gpu_memory()

            except Exception:
                print(f"  [ERROR] Batch failed:\n{traceback.format_exc()}")
                total_failures += len(valid_paths)

            finally:
                free_gpu_memory()

        print(f"          Done. Log → {log_file}\n")

    print(f"[Runner] Finished. "
          f"{total_images} image(s) captioned | {total_failures} failure(s).")


# ============================================================
#  Entry point
# ============================================================

if __name__ == "__main__":
    run(
        collected_data_root="/home/cavlab/Barkin/VLA_project/CARLA_Data/collected_data",
        model_name="Qwen/Qwen2.5-VL-7B-Instruct",
        start_from_town=START_FROM_TOWN,
        batch_size=BATCH_SIZE,
        max_new_tokens=256,
        verbose=True,
    )