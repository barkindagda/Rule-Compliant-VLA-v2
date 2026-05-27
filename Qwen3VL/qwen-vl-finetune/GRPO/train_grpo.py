#!/usr/bin/env python
# coding: utf-8
"""
Continuous-Action GRPO Fine-Tuning Script for Qwen3-VL-2B-Instruct (VLA)
Optimized for Native Multi-Modal Regression Heads with PyReason Verification
Features Exact Image Filepath Logging & Automatic Progress Plotting
"""

import sys
import os
import torch
import torch.nn as nn
import json
import random
import datetime
import re
import argparse
import matplotlib.pyplot as plt
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

# Resolve project structural paths matching SFT constraints
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
train_dir = os.path.join(repo_root, "qwenvl", "train")
for path in [repo_root, train_dir]:
    if path not in sys.path:
        sys.path.insert(0, path)

# Apply custom structural attention adjustments before loading modeling files
from trainer import replace_qwen2_vl_attention_class
from qwenvl.model.modeling_qwen3_vla import Qwen3VLA
from rule_verifier import PyReasonEvaluator

# ===============================
# 1. GLOBAL CONFIGURATION
# ===============================
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

MODEL_PATH = "/workspace/Qwen3VL/qwen-vl-finetune/checkpoints/vla_action_prediction_v6/checkpoint-1100"
BASE_MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"
DATASET_PATH = "/workspace/Qwen3VL/qwen-vl-finetune/GRPO/data_files/grpo_vla_dataset_v2_docker_remapped.json"

BETA = 0.04           # KL weight
NUM_PRE_Q = 4         # Group exploration count (G)
ALL_STEPS = 1000      
SAVE_STEPS = 100      
CLIP_PARAM = 0.2
ACTION_STD = 0.1      # Exploration noise variance parameter

evaluator = PyReasonEvaluator(log_file="grpo_symbolic_trace.log")

# Local storage array to plot results over steps without Tensorboard
reward_history = []

# ===============================
# 2. EVALUATION & VISUAL DASHBOARD
# ===============================

def print_visual_dashboard(step, sampled_actions, rule_breakdown, imitation_breakdown, telemetry_breakdown, advantages, total_rewards, sample_item):
    """Prints an ASCII visual dashboard mapping out the GRPO group exploration with raw telemetry and exact image paths."""
    
    # MODIFICATION: Extract the descriptive relative filepath structure starting from TownXX
    full_path = sample_item.get("image", "unknown/frame.png")
    town_match = re.search(r"(Town\d{2}/.+)$", full_path)
    exact_image_path = town_match.group(1) if town_match else full_path

    current_speed = float(sample_item.get("current_speed_kmh", 0.0))
    
    # Grab telemetry values from the first item in the sample group as a reference frame baseline
    tel = telemetry_breakdown[0]
    lead_m = f"{tel['dist_to_lead']:.2f} m" if tel['dist_to_lead'] is not None else "N/A"
    est_lead_m = f"{tel['estimated_dist_to_lead']:.2f} m" if tel['estimated_dist_to_lead'] is not None else "N/A"

    print("\n" + "="*95)
    print(f"🌟 GRPO VISUAL ROLLOUT DEMONSTRATION | STEP {step}")
    print(f"📸 EXACT IMAGE PATH: {exact_image_path}")
    print(f"📊 TELEMETRY: Current Speed: {current_speed:.2f} km/h | Speed Limit: {tel['speed_limit']:.1f} km/h")
    print(f"🚘 LEAD CAR:  Current Dist:  {lead_m} | Projected Future Dist (t+0.5s): {est_lead_m}")
    print("-" * 95)
    print(f"{'Index':<5} | {'Action (T, S)':<22} | {'rule_score':<10} | {'action_sim':<10} | {'total_reward':<12} | {'advantage':<9} | {'status'}")
    print("-" * 95)
    
    for i in range(sampled_actions.shape[0]):
        t = max(0.0, min(1.0, float(sampled_actions[i, 0].item())))
        s = max(-1.0, min(1.0, float(sampled_actions[i, 1].item())))
        r_score = rule_breakdown[i]
        a_sim = imitation_breakdown[i]
        total_r = total_rewards[i].item()
        adv = advantages[i].item()
        
        if r_score < 0:
            status = "🚨 VIOLATION"
        elif r_score > 0:
            status = "✅ PASSED"
        else:
            status = "⚪ NEUTRAL"
            
        print(f"G_{i:<2}  | T: {t:.2f}, S: {s:+.2f} | {r_score:^10.1f} | {a_sim:^10.3f} | {total_r:^12.3f} | {adv:^9.3f} | {status}")
    print("="*95 + "\n")


def evaluate_continuous_group(preds_tensor, sample_item, step, track_visuals=False):
    """Evaluates continuous action tensors, tracks statistics, and maps out rule execution boundaries."""
    rewards = []
    rule_scores_list = []
    imitation_scores_list = []
    telemetry_list = []
    
    current_speed = float(sample_item.get("current_speed_kmh", 0.0))
    speed_limit = float(sample_item.get("speed_limit", 50.0))
    dist_to_obstacle = float(sample_item.get("dist_to_obstacle", 50.0))
    symbolic_checks = sample_item.get("symbolic_checks", {})
    gt_actions = sample_item.get("action_labels", [0.0, 0.0])

    for i in range(preds_tensor.shape[0]):
        throttle = max(0.0, min(1.0, float(preds_tensor[i, 0].item())))
        steer = max(-1.0, min(1.0, float(preds_tensor[i, 1].item())))

        # Run conditional logic check utilizing the updated rule_verifier.py script
        rule_scores, telemetry_metrics = evaluator.evaluate_rules(
            pred_throttle=throttle, pred_steer=steer,
            current_speed_kmh=current_speed, speed_limit=speed_limit,
            dist_to_obstacle=dist_to_obstacle, symbolic_checks=symbolic_checks,
            log_id=f"GRPO_Step{step}_G{i}"
        )
        
        # Update your variable nomenclature mappings
        rule_score = float(sum(rule_scores.values()))
        action_sim = float(-0.5 * ((throttle - gt_actions[0])**2 + (steer - gt_actions[1])**2))
        total_reward = rule_score + action_sim
        
        rewards.append(total_reward)
        rule_scores_list.append(rule_score)
        imitation_scores_list.append(action_sim)
        telemetry_list.append(telemetry_metrics)
        
    rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
    advantages = (rewards_tensor - rewards_tensor.mean()) / (rewards_tensor.std() + 1e-4)

    if track_visuals:
        print_visual_dashboard(
            step=step, sampled_actions=preds_tensor, rule_breakdown=rule_scores_list,
            imitation_breakdown=imitation_scores_list, telemetry_breakdown=telemetry_list,
            advantages=advantages, total_rewards=rewards_tensor, sample_item=sample_item
        )
        
    return rewards_tensor, advantages

# ===============================
# 3. GRPO STEP LOGIC
# ===============================

def execute_continuous_grpo_step(model, processor, sample, device, optimizer, step):
    """Executes continuous GRPO optimization loops utilizing advantage scalar mappings."""
    conversations = sample["conversations"]
    img_path = sample["image"].replace("/home/cavlab/Barkin/VLA_project", "/workspace") if "/workspace" in sample["image"] else sample["image"]
    
    image_data = Image.open(img_path).convert("RGB")
    user_message = conversations[0]["value"]
    
    clean_user_message = user_message.replace("<image>\n", "").replace("<image>", "")
    messages = [
        {
            "role": "user", 
            "content": [
                {"type": "image", "image": image_data}, 
                {"type": "text", "text": clean_user_message}
            ]
        }
    ]
    
    base_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_text = base_prompt + "<text>\nReaction:\n</text>\n<action> <ACT_TOKEN>"
    
    inputs = processor(text=[prompt_text], images=[image_data], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    
    if hasattr(outputs, "action_preds") and outputs.action_preds is not None:
        action_mu = outputs.action_preds
    else:
        hidden_states = None
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            hidden_states = outputs.hidden_states
        elif hasattr(outputs, "base_model_output") and hasattr(outputs.base_model_output, "hidden_states"):
            hidden_states = outputs.base_model_output.hidden_states
            
        if hidden_states is not None:
            last_hidden = hidden_states[-1][:, -1, :].float()
            norm_layer = model.action_norm if hasattr(model, "action_norm") else model.base_model.model.action_norm
            head_layer = model.action_head if hasattr(model, "action_head") else model.base_model.model.action_head
            
            x = norm_layer(last_hidden)
            x = head_layer(x)
            action_mu = torch.cat([torch.sigmoid(x[:, 0:1]), torch.tanh(x[:, 1:2])], dim=1)
        else:
            raise RuntimeError("CRITICAL: Hidden state routing failed to extract policy distribution parameters.")
        
    sampled_actions = action_mu.repeat(NUM_PRE_Q, 1).detach()
    if NUM_PRE_Q > 1:
        noise = torch.randn_like(sampled_actions) * ACTION_STD
        sampled_actions = sampled_actions + noise

    # Reference pass sequence manually overriding PEFT adapters
    with torch.no_grad():
        if hasattr(model, "base_model"):
            model.base_model.disable_adapters = True
        try:
            ref_outputs = model(**inputs, output_hidden_states=True, return_dict=True)
            if hasattr(ref_outputs, "action_preds") and ref_outputs.action_preds is not None:
                ref_mu = ref_outputs.action_preds 
            else:
                ref_hidden_states = getattr(ref_outputs, "hidden_states", None) or getattr(getattr(ref_outputs, "base_model_output", None), "hidden_states", None)
                if ref_hidden_states is not None:
                    ref_hidden = ref_hidden_states[-1][:, -1, :].float()
                    norm_layer = model.action_norm if hasattr(model, "action_norm") else model.base_model.model.action_norm
                    head_layer = model.action_head if hasattr(model, "action_head") else model.base_model.model.action_head
                    rx = norm_layer(ref_hidden)
                    rx = head_layer(rx)
                    ref_mu = torch.cat([torch.sigmoid(rx[:, 0:1]), torch.tanh(rx[:, 1:2])], dim=1)
                else:
                    ref_mu = getattr(model, "action_preds", getattr(model.base_model.model, "action_preds", action_mu.detach()))
        finally:
            if hasattr(model, "base_model"):
                model.base_model.disable_adapters = False

    # Trigger Console Rollout Dashboard visualization explicitly every 10 steps
    show_visuals = (step % 10 == 0)
    total_rewards, advantages = evaluate_continuous_group(sampled_actions, sample, step, track_visuals=show_visuals)
    
    # Save the group mean total reward for your custom matplotlib tracking charts
    reward_history.append(float(total_rewards.mean().item()))

    if (total_rewards.max() - total_rewards.min()).item() < 0.01:
        return 0.0 
        
    adv_inputs = advantages.to(device).unsqueeze(1)

    current_mu_expanded = action_mu.repeat(NUM_PRE_Q, 1)
    ref_mu_expanded = ref_mu.repeat(NUM_PRE_Q, 1)
    
    log_probs_old = -0.5 * ((sampled_actions.to(device) - current_mu_expanded.detach()) / ACTION_STD) ** 2
    log_probs_new = -0.5 * ((sampled_actions.to(device) - current_mu_expanded) / ACTION_STD) ** 2
    log_probs_ref = -0.5 * ((sampled_actions.to(device) - ref_mu_expanded) / ACTION_STD) ** 2

    p_log_old = log_probs_old.sum(dim=-1, keepdim=True)
    p_log_new = log_probs_new.sum(dim=-1, keepdim=True)
    p_log_ref = log_probs_ref.sum(dim=-1, keepdim=True)

    ratio = torch.exp(p_log_new - p_log_old)
    clipped_ratio = torch.clamp(ratio, 1 - CLIP_PARAM, 1 + CLIP_PARAM)
    surrogate_loss = torch.min(ratio * adv_inputs, clipped_ratio * adv_inputs)

    kl_div = p_log_ref - p_log_new 
    loss = -(surrogate_loss - BETA * kl_div).mean()

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()

# ===============================
# 4. PLOTTING FUNCTION
# ===============================

def save_reward_plot():
    """Generates and saves a clean performance plot tracking mean total reward over steps."""
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(reward_history) + 1), reward_history, color='tab:blue', linewidth=1.5, label='Mean total_reward')
    plt.title('VLA GRPO Fine-Tuning: total_reward Over Training Steps')
    plt.xlabel('Training Steps')
    plt.ylabel('Scalar total_reward')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plot_path = "./grpo_reward_history.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

# ===============================
# 5. MAIN MOTOR RUNNER
# ===============================

def main():
    parser = argparse.ArgumentParser(description='Continuous Action VLA GRPO Engine')
    parser.add_argument('--gpu', type=int, default=0, help='Target CUDA GPU index')
    args = parser.parse_args()
    
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    
    print("\nInitializing System tracking configuration settings...")
    processor = AutoProcessor.from_pretrained(BASE_MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    special_tokens_dict = {'additional_special_tokens': ["<ACT_TOKEN>"]}
    tokenizer.add_special_tokens(special_tokens_dict)

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(BASE_MODEL_NAME)
    config.vocab_size = 151670 
    config._attn_implementation = "sdpa"

    print("Loading Base Architecture Layers...")
    base_model = Qwen3VLA.from_pretrained(BASE_MODEL_NAME, config=config, torch_dtype=torch.bfloat16)
    
    if hasattr(base_model, "config"):
        base_model.config.vocab_size = 151670
        
    base_model.resize_token_embeddings(len(tokenizer))
    
    print(f"Mounting Fine-Tuned SFT PEFT Adapters from: {MODEL_PATH}")
    model = PeftModel.from_pretrained(base_model, MODEL_PATH, torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()

    for name, param in model.named_parameters():
        if "lora_" in name or "action_" in name or "embed_tokens" in name or "lm_head" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    model.to(device)
    
    with open(DATASET_PATH, "r") as f:
        vla_dataset = json.load(f)
        
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-6, weight_decay=0.01)

    print("\n" + "="*50 + "\nLaunching Continuous VLA GRPO Engine\n" + "="*50)
    progress_bar = tqdm(range(1, ALL_STEPS + 1), desc="GRPO Steps")
    
    for step in progress_bar:
        random_sample = random.choice(vla_dataset)
        
        loss_val = execute_continuous_grpo_step(model, processor, random_sample, device, optimizer, step)
        progress_bar.set_description(f"Loss: {loss_val:.4f}")
        
        # Save checkpoints and update the charts periodically
        if step % SAVE_STEPS == 0:
            save_path = f"./checkpoints/grpo_continuous_vla_step_{step}"
            print(f"\nSaving weights and generating progress plots at step {step}...")
            save_reward_plot()
            
            try:
                model.save_pretrained(save_path)
                print("Checkpoint saved successfully!")
            except Exception as e:
                print(f"Executing manual parameter fallback save step... Reason: {e}")
                os.makedirs(save_path, exist_ok=True)
                trainable_state_dict = {k: v.cpu() for k, v in model.named_parameters() if v.requires_grad}
                torch.save(trainable_state_dict, os.path.join(save_path, "adapter_model.bin"))

    # Final execution wrap up save configuration
    save_reward_plot()
    print("Optimization phase complete. Progress chart saved to './grpo_reward_history.png'")

if __name__ == "__main__":
    main()