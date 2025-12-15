import json
import random
import logging
import re
import time
import itertools
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List, Tuple, Any
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import transformers

from . import data_list
from .rope2d import get_rope_index_25, get_rope_index_2, get_rope_index_3

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"
ACT_TOKEN = "<ACT_TOKEN>"

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def read_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def _make_abs_paths(base: Path, files: str) -> str:
    return f"{(base / files).resolve()}"


def update_processor_pixels(processor, data_args):
    logger = logging.getLogger(__name__)

    # --- Image Processor ---
    ip = processor.image_processor
    # Detailed logging removed for brevity, keeping logic
    if hasattr(ip, "min_pixels") and hasattr(ip, "max_pixels"):
        ip.min_pixels = data_args.min_pixels
        ip.max_pixels = data_args.max_pixels

    if hasattr(ip, "size") and isinstance(ip.size, dict):
        ip.size["shortest_edge"] = data_args.min_pixels
        ip.size["longest_edge"] = data_args.max_pixels

    # --- Video Processor ---
    if hasattr(processor, "video_processor") and processor.video_processor is not None:
        vp = processor.video_processor
        if hasattr(vp, "min_pixels"): vp.min_pixels = data_args.video_min_pixels
        if hasattr(vp, "max_pixels"): vp.max_pixels = data_args.video_max_pixels
        if hasattr(vp, "min_frames"): vp.min_frames = data_args.video_min_frames
        if hasattr(vp, "max_frames"): vp.max_frames = data_args.video_max_frames
        if hasattr(vp, "fps"): vp.fps = data_args.video_fps
        if hasattr(vp, "size") and isinstance(vp.size, dict):
            vp.size["shortest_edge"] = data_args.video_min_pixels
            vp.size["longest_edge"] = data_args.video_max_pixels

    return processor


def _build_messages(item: Dict[str, Any], base_path: Path) -> List[Dict[str, Any]]:
    # Extract and normalize images and videos
    images = item.get("image") or []
    if isinstance(images, str):
        images = [images]

    videos = item.get("video") or []
    if isinstance(videos, str):
        videos = [videos]

    # Build media pools with absolute paths
    image_pool = [
        {"type": "image", "image": _make_abs_paths(base_path, img)} for img in images
    ]
    video_pool = [
        {"type": "video", "video": _make_abs_paths(base_path, vid)} for vid in videos
    ]

    messages = []
    conversations = item["conversations"]
    
    # [CRITICAL] VLA Logic: Check for action labels
    has_actions = "action_labels" in item

    for i, turn in enumerate(conversations):
        role = "user" if turn["from"] == "human" else "assistant"
        text: str = turn["value"]

        # [CRITICAL] VLA Logic: Inject <ACT_TOKEN> 
        if has_actions and role == "assistant" and i == len(conversations) - 1:
            if ACT_TOKEN not in text: 
                text += f" {ACT_TOKEN}"

        if role == "user":
            content = []
            text_parts = re.split(r"(<image>|<video>)", text)

            for seg in text_parts:
                if seg == "<image>":
                    if not image_pool: raise ValueError("Not enough images")
                    content.append(image_pool.pop(0))
                elif seg == "<video>":
                    if not video_pool: raise ValueError("Not enough videos")
                    content.append(video_pool.pop(0))
                elif seg.strip():
                    content.append({"type": "text", "text": seg.strip()})
            messages.append({"role": role, "content": content})
        else:
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})

    if image_pool: raise ValueError(f"{len(image_pool)} unused images")
    if video_pool: raise ValueError(f"{len(video_pool)} unused videos")

    return messages


def preprocess_qwen_visual(sources, processor) -> Dict:
    if len(sources) != 1:
        raise ValueError(f"Expected 1 source, got {len(sources)}")

    source = sources[0]
    base_path = Path(source.get("data_path", ""))
    
    messages = _build_messages(source, base_path)

    full_result = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt"
    )

    input_ids = full_result["input_ids"]
    if isinstance(input_ids, list):
        input_ids = torch.tensor(input_ids).unsqueeze(0)

    labels = torch.full_like(input_ids, IGNORE_INDEX)

    input_ids_flat = input_ids[0].tolist()
    L = len(input_ids_flat)
    pos = 0
    while pos < L:
        if input_ids_flat[pos] == 77091: # <|im_start|>
            ans_start = pos + 2
            ans_end = ans_start
            while ans_end < L and input_ids_flat[ans_end] != 151645: # <|im_end|>
                ans_end += 1
            if ans_end < L:
                labels[0, ans_start : ans_end + 2] = input_ids[0, ans_start : ans_end + 2]
                pos = ans_end
        pos += 1

    full_result["labels"] = labels
    full_result["input_ids"] = input_ids

    # [CRITICAL] VLA Logic: Extract Labels
    if "action_labels" in source:
        full_result["action_labels"] = torch.tensor(
            source["action_labels"], dtype=torch.float32
        )

    return full_result


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, processor, data_args, custom_data_path=None):
        super(LazySupervisedDataset, self).__init__()

        # [CRITICAL UPDATE] Support loading specific Train vs Val files
        if custom_data_path:
            rank0_print(f"Loading direct data file: {custom_data_path}")
            dataset_list = [{
                "annotation_path": custom_data_path,
                "data_path": str(Path(custom_data_path).parent),
                "sampling_rate": 1.0
            }]
        else:
            dataset = data_args.dataset_use.split(",")
            dataset_list = data_list(dataset)
            rank0_print(f"Loading datasets from registry: {dataset_list}")

        self.video_max_total_pixels = getattr(data_args, "video_max_total_pixels", 1664 * 28 * 28)
        self.video_min_total_pixels = getattr(data_args, "video_min_total_pixels", 256 * 28 * 28)
        self.model_type = data_args.model_type
        
        if data_args.model_type == "qwen3vl":
            self.get_rope_index = get_rope_index_3
        elif data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        elif data_args.model_type == "qwen2vl":
            self.get_rope_index = get_rope_index_2
        else:
            raise ValueError(f"model_type: {data_args.model_type} not supported")

        list_data_dict = []

        for data in dataset_list:
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                annotations = json.load(open(data["annotation_path"], "r"))
            
            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                annotations = random.sample(annotations, int(len(annotations) * sampling_rate))
            
            for ann in annotations:
                if isinstance(ann, list):
                    for sub_ann in ann: sub_ann["data_path"] = data["data_path"]
                else:
                    ann["data_path"] = data["data_path"]
            list_data_dict += annotations

        rank0_print(f"Total samples: {len(list_data_dict)}")
        
        random.shuffle(list_data_dict)

        processor = update_processor_pixels(processor, data_args)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.data_args = data_args
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        self.list_data_dict = list_data_dict

        if data_args.data_packing:
            self.item_fn = self._get_packed_item
        else:
            self.item_fn = self._get_item

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(sum(len(conv["value"].split()) for conv in sample["conversations"]) + img_tokens)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv["value"].split()) for conv in sample["conversations"])
            cur_len = cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            length_list.append(cur_len)
        return length_list

    @property
    def pre_calculated_length(self):
        if "num_tokens" in self.list_data_dict[0]:
            return np.array([sample["num_tokens"] for sample in self.list_data_dict])
        return np.array([1] * len(self.list_data_dict))

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        try:
            sources = self.list_data_dict[i]
            if isinstance(sources, dict): sources = [sources]
            return self.item_fn(sources)
        except Exception as e:
            print(f"Failed sample {i}: {e}. Trying next.")
            try:
                next_i = min(i + 1, len(self.list_data_dict) - 1)
                sources = self.list_data_dict[next_i]
                if isinstance(sources, dict): sources = [sources]
                return self.item_fn(sources)
            except Exception:
                raise e

    def _get_item(self, sources) -> Dict[str, torch.Tensor]:
        data_dict = preprocess_qwen_visual(sources, self.processor)
        seq_len = data_dict["input_ids"][0].size(0)
        
        # [CRITICAL FIX] Boolean ambiguity fix
        # Ensure we check 'is not None' before treating it as boolean
        grid_thw = data_dict.get("image_grid_thw")
        if grid_thw is not None:
             if isinstance(grid_thw, torch.Tensor) or not isinstance(grid_thw, Sequence):
                 grid_thw = [grid_thw]
        
        video_grid_thw = data_dict.get("video_grid_thw")
        second_per_grid_ts = None
        if video_grid_thw is not None:
            if isinstance(video_grid_thw, torch.Tensor) or not isinstance(video_grid_thw, Sequence):
                 video_grid_thw = [video_grid_thw]
            
            second_per_grid_ts = [self.processor.video_processor.temporal_patch_size / self.processor.video_processor.fps] * len(video_grid_thw)

        position_ids, _ = self.get_rope_index(
            self.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.cat(grid_thw, dim=0) if grid_thw else None,
            video_grid_thw=torch.cat(video_grid_thw, dim=0) if video_grid_thw else None,
            second_per_grid_ts=second_per_grid_ts
        )

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [seq_len]
        return data_dict

    def _get_packed_item(self, sources) -> Dict[str, torch.Tensor]:
        if isinstance(sources, dict): return self._get_item([sources])
        
        data_list = []
        for source in sources:
            if isinstance(source, dict): source = [source]
            data_list.append(self._get_item(source))

        input_ids = torch.cat([d["input_ids"] for d in data_list], dim=1)
        labels = torch.cat([d["labels"] for d in data_list], dim=1)
        position_ids = torch.cat([d["position_ids"] for d in data_list], dim=2)
        attention_mask = [d["attention_mask"][0] for d in data_list if "attention_mask" in d]
        
        new_data_dict = {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "attention_mask": attention_mask if attention_mask else None,
        }

        # [CRITICAL] VLA Logic: Pack Action Labels
        if any("action_labels" in d for d in data_list):
            new_data_dict["action_labels"] = torch.cat(
                [d["action_labels"].unsqueeze(0) for d in data_list if "action_labels" in d], dim=0
            )

        if any("pixel_values" in d for d in data_list):
            new_data_dict["pixel_values"] = torch.cat([d["pixel_values"] for d in data_list if "pixel_values" in d], dim=0)
            new_data_dict["image_grid_thw"] = torch.cat([d["image_grid_thw"] for d in data_list if "image_grid_thw" in d], dim=0)
        
        if any("pixel_values_videos" in d for d in data_list):
            new_data_dict["pixel_values_videos"] = torch.cat([d["pixel_values_videos"] for d in data_list if "pixel_values_videos" in d], dim=0)
            new_data_dict["video_grid_thw"] = torch.cat([d["video_grid_thw"] for d in data_list if "video_grid_thw" in d], dim=0)

        return new_data_dict


def pad_and_cat(tensor_list):
    max_length = max(tensor.shape[2] for tensor in tensor_list)
    padded_tensors = []
    for tensor in tensor_list:
        pad_length = max_length - tensor.shape[2]
        padded_tensors.append(torch.nn.functional.pad(tensor, (0, pad_length), "constant", 1))
    return torch.cat(padded_tensors, dim=1)


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels", "position_ids"))
        input_ids = [ids.squeeze(0) for ids in input_ids]
        labels = [ids.squeeze(0) for ids in labels]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        position_ids = pad_and_cat(position_ids)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        position_ids = position_ids[:, :, : self.tokenizer.model_max_length]
        
        batch = dict(input_ids=input_ids, labels=labels, attention_mask=input_ids.ne(self.tokenizer.pad_token_id))
        
        images = [instance["pixel_values"] for instance in instances if "pixel_values" in instance]
        if images:
            batch["pixel_values"] = torch.cat(images, dim=0)
            batch["image_grid_thw"] = torch.cat([instance["image_grid_thw"] for instance in instances if "image_grid_thw" in instance], dim=0)
        else:
            batch["pixel_values"] = None; batch["image_grid_thw"] = None
            
        videos = [instance["pixel_values_videos"] for instance in instances if "pixel_values_videos" in instance]
        if videos:
            batch["pixel_values_videos"] = torch.cat(videos, dim=0)
            batch["video_grid_thw"] = torch.cat([instance["video_grid_thw"] for instance in instances if "video_grid_thw" in instance], dim=0)
        else:
            batch["pixel_values_videos"] = None; batch["video_grid_thw"] = None

        batch["position_ids"] = position_ids

        # [CRITICAL] VLA Logic: Collator Stack
        if len(instances) > 0 and "action_labels" in instances[0]:
            batch["action_labels"] = torch.stack([instance["action_labels"] for instance in instances])
            
        return batch


@dataclass
class FlattenedDataCollatorForSupervisedDataset(DataCollatorForSupervisedDataset):
    tokenizer: transformers.PreTrainedTokenizer
    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids, attention_mask = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels", "position_ids", "attention_mask"))
        attention_mask = list(itertools.chain(*(instance["attention_mask"] for instance in instances if "attention_mask" in instance)))
        seq_lens = torch.tensor([0] + attention_mask, dtype=torch.int32)
        cumsum_seq_lens = torch.cumsum(seq_lens, dim=0, dtype=torch.int32)
        input_ids = torch.cat(input_ids, dim=1)
        labels = torch.cat(labels, dim=1)
        position_ids = torch.cat(position_ids, dim=2)

        batch = dict(input_ids=input_ids, labels=labels, attention_mask=cumsum_seq_lens, position_ids=position_ids)
        
        images = [instance["pixel_values"] for instance in instances if "pixel_values" in instance]
        if images:
            batch["pixel_values"] = torch.cat(images, dim=0)
            batch["image_grid_thw"] = torch.cat([instance["image_grid_thw"] for instance in instances if "image_grid_thw" in instance], dim=0)
        else: batch["pixel_values"] = None; batch["image_grid_thw"] = None
        
        videos = [instance["pixel_values_videos"] for instance in instances if "pixel_values_videos" in instance]
        if videos:
            batch["pixel_values_videos"] = torch.cat(videos, dim=0)
            batch["video_grid_thw"] = torch.cat([instance["video_grid_thw"] for instance in instances if "video_grid_thw" in instance], dim=0)
        else: batch["pixel_values_videos"] = None; batch["video_grid_thw"] = None
        
        # [CRITICAL] VLA Logic: Flattened Collator Cat
        if len(instances) > 0 and "action_labels" in instances[0]:
            action_labels = [instance["action_labels"] for instance in instances]
            batch["action_labels"] = torch.cat([al.unsqueeze(0) if al.dim() == 1 else al for al in action_labels], dim=0)

        return batch


def make_supervised_data_module(processor, data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    
    # [CRITICAL UPDATE] Logic to handle Train AND Validation separately
    train_path = getattr(data_args, "data_path", None)
    eval_path = getattr(data_args, "eval_data_path", None)
    
    # Create Train Dataset (using custom path if provided)
    train_dataset = LazySupervisedDataset(processor, data_args=data_args, custom_data_path=train_path)
    
    # Create Eval Dataset (if path provided)
    eval_dataset = None
    if eval_path:
        rank0_print(f"Validation data detected: {eval_path}")
        eval_dataset = LazySupervisedDataset(processor, data_args=data_args, custom_data_path=eval_path)
    
    if data_args.data_flatten or data_args.data_packing:
        data_collator = FlattenedDataCollatorForSupervisedDataset(processor.tokenizer)
    else:
        data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)
        
    return dict(
        train_dataset=train_dataset, 
        eval_dataset=eval_dataset, 
        data_collator=data_collator
    )


if __name__ == "__main__":
    pass