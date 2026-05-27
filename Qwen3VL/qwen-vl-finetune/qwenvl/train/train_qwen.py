import os
import logging
import pathlib
import torch
import transformers
import sys
import random
from pathlib import Path
import torch.nn.functional as F

# [CRITICAL] Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

try:
    from qwenvl.model.modeling_qwen3_vla import Qwen3VLA
    print("✅ Custom Qwen3VLA architecture imported successfully.")
except ImportError:
    print("⚠️ WARNING: modeling_qwen3_vla.py not found. Falling back to standard Qwen2VL.")
    from transformers import Qwen2VLForConditionalGeneration as Qwen3VLA

from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer, TrainerCallback, AutoTokenizer
from transformers.modeling_outputs import ModelOutput

local_rank = None

def rank0_print(*args):
    if local_rank == 0:
        print(*args)

class MyTrainer(Trainer):
    """Custom Trainer that perfectly synchronizes custom losses with TensorBoard."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Setup accumulators for gradient accumulation steps
        self.custom_text_loss = 0.0
        self.custom_action_loss = 0.0
        self.custom_loss_steps = 0

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]

        # 1. Accumulate custom losses silently during the forward pass
        try:
            if hasattr(outputs, "text_loss"):
                self.custom_text_loss += outputs.text_loss.detach().cpu().item()
            if hasattr(outputs, "action_loss"):
                self.custom_action_loss += outputs.action_loss.detach().cpu().item()
            self.custom_loss_steps += 1
        except Exception:
            pass

        if return_outputs:
            return loss, outputs
        return loss
def log(self, logs: dict, **kwargs) -> None:
        # 2. Intercept the official logging step!
        if self.custom_loss_steps > 0:
            avg_text_loss = self.custom_text_loss / self.custom_loss_steps
            avg_action_loss = self.custom_action_loss / self.custom_loss_steps
            
            # Add to the official logs dictionary
            logs["train_text_loss"] = avg_text_loss
            logs["train_action_loss"] = avg_action_loss
            
            # Print to console so you can see it live
            rank0_print(f"📉 Step {self.state.global_step} | Total Loss: {logs.get('loss', 0):.4f} | Text Loss: {avg_text_loss:.4f} | Action Loss: {avg_action_loss:.4f}")
            
            # Reset accumulators for the next logging step
            self.custom_text_loss = 0.0
            self.custom_action_loss = 0.0
            self.custom_loss_steps = 0
            
        # [CRITICAL FIX] Pass **kwargs to the parent so HF doesn't crash on start_time
        super().log(logs, **kwargs)
        
class ActionMetricsCallback(TrainerCallback):
    """Logs Trainable Params to TensorBoard and prints GT vs Pred comparison."""
    
    def on_train_begin(self, args, state, control, **kwargs):
        """Calculates and logs the number of trainable parameters at the start."""
        # [FIX] Safely grab the explicitly attached trainer
        trainer = getattr(self, "trainer", None)
        if trainer is None: return
        
        model = trainer.model
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        
        # Log as scalars to TensorBoard
        trainer.log({
            "stats/trainable_parameters": float(trainable_params),
            "stats/total_parameters": float(total_params),
            "stats/trainable_ratio": float(trainable_params / total_params) if total_params > 0 else 0.0
        })
        
        rank0_print(f"\n📊 TENSORBOARD LOGGED: {trainable_params:,} trainable parameters.\n")

    def on_evaluate(self, args, state, control, **kwargs):
        """Performs detailed evaluation and prints a GT vs Prediction table."""
        # [FIX] Safely grab the explicitly attached trainer
        trainer = getattr(self, "trainer", None)
        if trainer is None: return
        
        model = trainer.model
        eval_dataloader = trainer.get_eval_dataloader()
        device = model.device
        all_preds, all_labels = [], []
        
        model.eval()
        with torch.no_grad():
            for batch in eval_dataloader:
                batch_t = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                outputs = model(**batch_t, return_dict=True)

                preds = None
                if hasattr(outputs, "action_preds"):
                    preds = outputs.action_preds.detach().cpu()
                elif hasattr(model, "action_head"): # Fallback for PEFT/Wrappers
                    last_hidden = outputs.hidden_states[-1][:, -1, :].float()
                    x = model.action_norm(last_hidden)
                    x = model.action_head(x)
                    preds = torch.cat([torch.sigmoid(x[:, 0:1]), torch.tanh(x[:, 1:2])], dim=1).detach().cpu()

                labels = batch_t.get("action_labels", batch_t.get("labels")).detach().cpu()
                if labels.ndim == 3 and labels.shape[1] == 1: labels = labels.squeeze(1)

                if preds is not None:
                    all_preds.append(preds)
                    all_labels.append(labels)

        if all_preds and all_labels:
            preds = torch.cat(all_preds, dim=0)
            labels = torch.cat(all_labels, dim=0)
            mae = torch.mean(torch.abs(preds - labels), dim=0)

            # Console Table Printing
            rank0_print("\n" + "="*75)
            rank0_print(f"{'Index':<7} | {'GT Throttle':<12} | {'Pred Throttle':<14} || {'GT Steer':<10} | {'Pred Steer':<10}")
            rank0_print("-" * 75)
            
            sample_indices = random.sample(range(len(preds)), min(5, len(preds)))
            for idx in sample_indices:
                gt_t, gt_s = labels[idx, 0].item(), labels[idx, 1].item()
                pr_t, pr_s = preds[idx, 0].item(), preds[idx, 1].item()
                warn = " ⚠️" if (gt_s * pr_s < 0 and abs(gt_s) > 0.1) else ""
                rank0_print(f"Sample {idx:<2} | {gt_t:<12.3f} | {pr_t:<14.3f} || {gt_s:<10.3f} | {pr_s:<10.3f}{warn}")
            
            rank0_print("="*75)
            rank0_print(f"📉 Validation MAE -> Throttle: {mae[0]:.4f} | Steer: {mae[1]:.4f}\n")

            trainer.log({
                "eval/mae_throttle": float(mae[0].item()),
                "eval/mae_steer": float(mae[1].item())
            })

def safe_save_model_for_hf_trainer(trainer: Trainer, output_dir: str):
    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return
    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        trainer._save(output_dir, state_dict=cpu_state_dict)

def train(attn_implementation="flash_attention_2"):
    global local_rank
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank
    
    os.makedirs(training_args.output_dir, exist_ok=True)

    # Model Loading
    model = Qwen3VLA.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        attn_implementation=attn_implementation,
        dtype=(torch.bfloat16 if training_args.bf16 else None),
    )
    model.config.use_cache = False

    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    # Register ACT_TOKEN
    special_tokens_dict = {'additional_special_tokens': ["<ACT_TOKEN>"]}
    tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    
    # Initialize ACT_TOKEN with '.' weights for stability
    input_embeds = model.get_input_embeddings().weight.data
    act_id = tokenizer.convert_tokens_to_ids("<ACT_TOKEN>")
    dot_id = tokenizer.convert_tokens_to_ids(".")
    input_embeds[act_id] = input_embeds[dot_id]

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        lora_config = LoraConfig(
            r=training_args.lora_r or 16,
            lora_alpha=training_args.lora_alpha or 32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=["action_head", "action_norm", "embed_tokens", "lm_head"],
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

    data_module = make_supervised_data_module(processor, data_args=data_args)

    # [FIX] 1. Create the callback independently
    metrics_callback = ActionMetricsCallback()

    # [FIX] 2. Pass it to the Trainer
    trainer = MyTrainer(
        model=model, 
        processing_class=tokenizer, 
        args=training_args, 
        callbacks=[metrics_callback], 
        **data_module
    )

    # [FIX] 3. Explicitly attach the trainer to the callback
    metrics_callback.trainer = trainer

    trainer.train(resume_from_checkpoint=bool(list(pathlib.Path(training_args.output_dir).glob("checkpoint-*"))))
    
    safe_save_model_for_hf_trainer(trainer, training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

if __name__ == "__main__":
    train()