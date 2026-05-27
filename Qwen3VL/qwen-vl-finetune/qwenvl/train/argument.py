import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)
    rope_scaling_factor: float = field(default=1.0)
    rope_scaling_type: str = field(default="linear")

@dataclass
class DataArguments:
    # [CRITICAL ADDITION] Required for main.py data passing
    data_path: Optional[str] = field(
        default=None, metadata={"help": "Path to the training data json file."}
    )
    eval_data_path: Optional[str] = field(
        default=None, metadata={"help": "Path to the validation data json file."}
    )
    
    dataset_use: str = field(default="")
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    video_max_pixels: int = field(default=1024 * 28 * 28)
    video_min_pixels: int = field(default=256 * 28 * 28)
    video_fps: float = 2.0
    
    # [CRITICAL ADDITION] Required for data_processor.py logic
    model_type: str = field(default="qwen2vl")
    video_max_total_pixels: int = field(default=1664 * 28 * 28)
    video_min_total_pixels: int = field(default=256 * 28 * 28)

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None

    # Evaluation controls (added so HfArgumentParser accepts launcher flags)
    evaluation_strategy: str = field(default="no")
    eval_steps: int = field(default=100)

    ## LoRA Config
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.0)
    # [CRITICAL ADDITION] Required by train_qwen.py
    lora_bias: str = field(default="none")
    lora_target_modules: Optional[List[str]] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )