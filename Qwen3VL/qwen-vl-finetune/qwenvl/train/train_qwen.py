# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import sys
from pathlib import Path

# [CRITICAL] Add project root to path so we can import 'modeling_qwen3_vla'
# This assumes train_qwen.py is in qwenvl/train/
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

# =================================================================
# [CUSTOM] VLA Architecture Import
# This allows us to use your custom 'action_head' logic
# =================================================================
try:
    # Try importing your custom class from the file in the root directory
    from qwenvl.model.modeling_qwen3_vla import Qwen3VLA
    print("✅ Custom Qwen3VLA architecture imported successfully.")
except ImportError:
    print("⚠️ WARNING: modeling_qwen3_vla.py not found. Falling back to standard Qwen2VL.")
    # Fallback to avoid crashing, but VLA features will be broken
    from transformers import Qwen2VLForConditionalGeneration as Qwen3VLA

from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False
        
    # [MODIFIED] Ensure Action Head is always trainable
    if hasattr(model, "action_head"):
        for n, p in model.action_head.named_parameters():
            p.requires_grad = True
        print("✅ Action Head is set to Trainable.")


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    # =========================================================
    # [CRITICAL FIX] Model Loading Logic
    # We force usage of Qwen3VLA regardless of the model name "qwen2"
    # because that class contains our Action Head logic.
    # =========================================================
    print(f"🚀 Initializing Model from: {model_args.model_name_or_path}")

    # Case 1: Qwen2-VL (Your specific model)
    if "qwen2" in model_args.model_name_or_path.lower() and "2.5" not in model_args.model_name_or_path:
        print("💡 Detected Qwen2-VL. Wrapping in custom Qwen3VLA class for Action Head support.")
        model = Qwen3VLA.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2vl"
        
    # Case 2: Qwen3 / Future models
    elif "qwen3" in model_args.model_name_or_path.lower():
        print("💡 Detected Qwen3. Using Qwen3VLA directly.")
        model = Qwen3VLA.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
        
    # Case 3: Fallback (Standard Loading)
    else:
        print("⚠️ Model type not explicitly recognized. Forcing VLA wrapper anyway.")
        model = Qwen3VLA.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2vl"

    print(f'✅ Model initialized. Class: {model.__class__.__name__}')
    
    # ---------------------------------------------------------

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
    )

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    # =========================================================
    # [MODIFIED] VLA: Register Special Action Token
    # =========================================================
    special_tokens_dict = {'additional_special_tokens': ["<ACT_TOKEN>"]}
    num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
    
    if num_added_toks > 0:
        print(f"✅ Added {num_added_toks} special token(s): <ACT_TOKEN>")
        model.resize_token_embeddings(len(tokenizer))
        
        # Initialize new token embedding for stability
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data
        act_token_id = tokenizer.convert_tokens_to_ids("<ACT_TOKEN>")
        period_token_id = tokenizer.convert_tokens_to_ids(".")
        
        # Copy weights from a neutral token ('.') to start training from a stable point
        if act_token_id < len(input_embeddings) and period_token_id < len(input_embeddings):
            input_embeddings[act_token_id] = input_embeddings[period_token_id]
            output_embeddings[act_token_id] = output_embeddings[period_token_id]
    # =========================================================

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        # [MODIFIED] LoRA Config to train Action Head
        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            
            # [CRITICAL] Do NOT freeze these modules!
            # action_head: Needs full training
            # embed_tokens: Needs training for the new <ACT_TOKEN>
            # lm_head: Needs training for the new token prediction
            modules_to_save=["action_head", "embed_tokens", "lm_head"],
            
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    else:
        set_model(model_args, model)

    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    processor.save_pretrained(training_args.output_dir)
    # Save tokenizer too since we modified it
    tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")