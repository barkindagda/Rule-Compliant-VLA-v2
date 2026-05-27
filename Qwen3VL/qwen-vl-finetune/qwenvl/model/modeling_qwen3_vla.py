import os
import logging
import pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
import sys
from pathlib import Path
from transformers.modeling_outputs import CausalLMOutputWithPast

# [CRITICAL] Add project root to path so we can import 'modeling_qwen3_vla'
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

try:
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLConfig
    PARENT_CLASS = Qwen3VLForConditionalGeneration
    print("✅ Detected Transformers with Qwen3VL support. Using native Qwen3 classes.")
except ImportError:
    print("⚠️ Qwen3VL classes not found. Falling back to Qwen2VL (Compatibility Mode).")
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLConfig
    PARENT_CLASS = Qwen2VLForConditionalGeneration

class Qwen3VLA(PARENT_CLASS):
    def __init__(self, config):
        super().__init__(config)
        
        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None and hasattr(config, "text_config"):
            hidden_size = getattr(config.text_config, "hidden_size", None)
        if hidden_size is None and hasattr(config, "llm_config"):
             hidden_size = getattr(config.llm_config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = 1536 

        print(f"✅ Initializing VLA Action Head with input size: {hidden_size}")
        
        # [SAFETY RAIL 1] LayerNorm in fp32
        self.action_norm = nn.LayerNorm(hidden_size, dtype=torch.float32)

        # [ARCHITECTURE] The Head - Keep in fp32 to avoid NaN in bfloat16
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden_size, 2, dtype=torch.float32)  # Output: [Throttle/Brake, Steer]
        )
        
        # [SAFETY RAIL 2] Small Initialization
        for m in self.action_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        self.action_head.requires_grad_(True)
        self.action_norm.requires_grad_(True)

    def get_input_embeddings(self):
        if hasattr(self, "language_model"):
            return self.language_model.get_input_embeddings()
        elif hasattr(self, "model") and hasattr(self.model, "embed_tokens"):
             return self.model.embed_tokens
        else:
             return super().get_input_embeddings()

    def set_input_embeddings(self, value):
        if hasattr(self, "language_model"):
            self.language_model.set_input_embeddings(value)
        elif hasattr(self, "model") and hasattr(self.model, "embed_tokens"):
             self.model.embed_tokens = value
        else:
             super().set_input_embeddings(value)

    def enable_input_require_grads(self):
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        self.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
        mm_token_type_ids=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        labels=None,
        action_labels=None,
        action_mask=None,
        **kwargs
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            **kwargs
        )
        
        hidden_states = outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)
        # Keep lm_logits in its original dtype to save memory. Cast to fp32
        # only when computing the text cross-entropy loss below.

        action_loss = torch.tensor(0.0, device=hidden_states.device)
        
        if action_labels is not None and action_mask is not None:
            # 1. [CRITICAL] Filter out samples with action_mask == 0 (no valid action labels)
            if action_mask.dim() == 0:
                action_mask = action_mask.unsqueeze(0)
            valid_mask = action_mask > 0.5
            
            # If all samples are dummy (no valid actions), skip action loss
            if not valid_mask.any():
                action_loss = torch.tensor(0.0, device=hidden_states.device)
            else:
                # 2. Identify the hidden state of the token predicting the action
                if attention_mask is not None:
                    sequence_lengths = attention_mask.sum(dim=1) - 1
                    sequence_lengths = sequence_lengths.clamp(min=0, max=hidden_states.shape[1] - 1)
                    batch_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
                    last_token_hidden = hidden_states[batch_indices, sequence_lengths]
                else:
                    last_token_hidden = hidden_states[:, -1, :] 

                # 3. [CRITICAL FIX] Cast to fp32 before action head to avoid NaN in bfloat16
                last_token_hidden_fp32 = last_token_hidden.float()
                
                # Ensure action layers are in fp32 (they may have been converted by deepspeed)
                self.action_norm = self.action_norm.float()
                self.action_head = self.action_head.float()
                
                # 4. Process through Action Head (all in fp32)
                normalized_hidden = self.action_norm(last_token_hidden_fp32)
                raw_actions = self.action_head(normalized_hidden)
                
                # 5. Split activations by action type:
                #    - throttle (index 0): Sigmoid (0 to 1) 
                #    - steering (index 1): Tanh (-1 to 1)
                throttle_pred = torch.sigmoid(raw_actions[:, 0])
                steering_pred = torch.tanh(raw_actions[:, 1])
                action_preds = torch.stack([throttle_pred, steering_pred], dim=1)
                
                # Clamp predictions to avoid NaN propagation
                action_preds = torch.clamp(action_preds, min=-0.99, max=0.99)
                
                # 6. Shape Alignment: Remove extra dimensions
                if action_labels.dim() == 3:
                    action_labels = action_labels.squeeze(1)

                # =================================================================
                # 7. [CUSTOM ACTION LOSS] Preventing "Regression to the Mean"
                # =================================================================
                pred_throttle = action_preds[:, 0]
                pred_steer = action_preds[:, 1]
                
                gt_throttle = action_labels[:, 0].to(action_preds.dtype)
                gt_steer = action_labels[:, 1].to(action_preds.dtype)

                # A. Throttle Loss: Smooth L1 (Huber Loss)
                # Acts like L1 for large errors, but L2 (smooths out) for small adjustments.
                throttle_loss = F.smooth_l1_loss(
                    pred_throttle, gt_throttle, beta=0.1, reduction='none'
                )

                # B. Steering Loss: L1 + Sign Penalty
                steer_l1 = F.l1_loss(pred_steer, gt_steer, reduction='none')
                
                # Sign Mismatch Penalty: If pred and GT are opposite signs, their product is negative.
                # ReLU turns that negative product into a massive positive penalty.
                direction_mismatch = torch.relu(-pred_steer * gt_steer)
                sign_penalty = direction_mismatch * 5.0  # Heavy penalty for turning the wrong way
                
                steer_loss = steer_l1 + sign_penalty

                # C. Combine Losses (Weighting Steering 1.5x heavier for safety)
                raw_loss = throttle_loss + (steer_loss * 1.5)
                # =================================================================
                
                # [STABILITY FIX] Replace any NaN losses with 0 (safety measure)
                raw_loss = torch.where(torch.isnan(raw_loss), torch.zeros_like(raw_loss), raw_loss)
                
                # 8. Apply valid_mask to zero out loss for dummy samples
                masked_loss = raw_loss * valid_mask.to(raw_loss.dtype)
                num_valid = valid_mask.sum().float() + 1e-6
                action_loss = masked_loss.sum() / num_valid

        loss = None
        text_loss = torch.tensor(0.0, device=hidden_states.device)

        if labels is not None:
            from torch.nn import CrossEntropyLoss
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Cast only the shifted logits to float32 for the loss computation to reduce peak memory
            shift_logits_fp32 = shift_logits.float()
            loss_fct = CrossEntropyLoss()
            vocab_size = shift_logits_fp32.size(-1)
            text_loss = loss_fct(shift_logits_fp32.view(-1, vocab_size), shift_labels.view(-1))
            
        # [FIX] Scaling alpha to 10.0 to balance regression vs. text cross-entropy
        alpha = 10.0 
        
        if labels is not None:
            loss = text_loss + (alpha * action_loss)
        elif action_labels is not None:
            loss = action_loss

        # Only include large optional tensors if explicitly requested to
        out_hidden_states = None
        out_attentions = None
        # Respect explicit kwargs or model config for returning hidden states / attentions
        if kwargs.get("output_hidden_states") or getattr(self.config, "output_hidden_states", False):
            out_hidden_states = outputs.hidden_states
        if kwargs.get("output_attentions") or getattr(self.config, "output_attentions", False):
            out_attentions = outputs.attentions

        out = CausalLMOutputWithPast(
            loss=loss,
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=out_hidden_states,
            attentions=out_attentions,
        )

        # Attach component losses as attributes so external Trainer/Callbacks can read them
        try:
            out.text_loss = text_loss if isinstance(text_loss, torch.Tensor) else torch.tensor(text_loss, device=hidden_states.device)
            out.action_loss = action_loss if isinstance(action_loss, torch.Tensor) else torch.tensor(action_loss, device=hidden_states.device)
            
            # [CRITICAL FIX] Export the action predictions so the Evaluation Callback can see them!
            if 'action_preds' in locals():
                out.action_preds = action_preds.detach()
                
        except Exception:
            pass

        return out