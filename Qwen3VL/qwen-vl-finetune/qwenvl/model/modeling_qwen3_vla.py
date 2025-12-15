import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
import logging

# =================================================================
# [CRITICAL] DYNAMIC ARCHITECTURE SELECTION
# =================================================================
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
        
        # 1. ROBUST HIDDEN SIZE FINDER
        hidden_size = getattr(config, "hidden_size", None)
        
        if hidden_size is None and hasattr(config, "text_config"):
            hidden_size = getattr(config.text_config, "hidden_size", None)
            
        if hidden_size is None and hasattr(config, "llm_config"):
             hidden_size = getattr(config.llm_config, "hidden_size", None)

        if hidden_size is None:
            print("⚠️ Warning: Hidden size not found. Defaulting to 1536 (2B Standard).")
            hidden_size = 1536 

        # 2. Define Action Head
        print(f"✅ Initializing VLA Action Head with input size: {hidden_size}")
        
        # MLP Head for Thinking Models (Linear -> GELU -> Linear)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 2) # Output: [Throttle, Steer]
        )
        
        # Initialize weights
        for m in self.action_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        self.action_head.requires_grad_(True)

    # =================================================================
    # [CRITICAL FIX 1] Explicitly point to Language Model Embeddings
    # =================================================================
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

    # =================================================================

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        labels=None,
        action_labels=None,
        action_mask=None, # Optional mask support
        **kwargs
    ):
        # 1. Run Base Model
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            **kwargs
        )
        
        hidden_states = outputs.last_hidden_state

        # 2. Text Logits
        lm_logits = self.lm_head(hidden_states)
        lm_logits = lm_logits.float()

        # 3. Action Regression Logic
        action_loss = 0.0
        
        if action_labels is not None:
            # [CRITICAL FIX] Find the actual last token, ignoring padding
            if attention_mask is not None:
                # Calculate the index of the last non-padding token
                # attention_mask is typically (batch, seq_len), 1 for valid, 0 for pad
                # .sum(dim=1) gives length, -1 gives index
                sequence_lengths = attention_mask.sum(dim=1) - 1
                
                # Ensure indices are within bounds
                sequence_lengths = sequence_lengths.clamp(min=0, max=hidden_states.shape[1] - 1)
                
                # Gather the hidden states at those specific indices
                # Shape: (batch_size, hidden_size)
                batch_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
                last_token_hidden = hidden_states[batch_indices, sequence_lengths]
            else:
                # Fallback if no mask (batch size 1 or full batch)
                last_token_hidden = hidden_states[:, -1, :] 

            # Predict
            action_preds = self.action_head(last_token_hidden)
            
            # Calculate Loss (MSE)
            loss_fct_action = nn.MSELoss(reduction='none') # Use reduction='none' to apply mask later
            loss = loss_fct_action(action_preds, action_labels.to(action_preds.dtype))
            
            # Apply Action Mask (if provided by data processor)
            # This ensures we don't train regression on pure text samples
            if action_mask is not None:
                # action_mask shape: (batch_size, 1) or (batch_size)
                if action_mask.dim() == 1:
                    action_mask = action_mask.unsqueeze(1) # (batch, 1)
                loss = loss * action_mask.to(loss.device)
            
            action_loss = loss.mean()

        # 4. Standard Text Loss
        loss = None
        if labels is not None:
            from torch.nn import CrossEntropyLoss
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            
            # Get vocab size directly from logits shape
            vocab_size = lm_logits.size(-1)
            
            text_loss = loss_fct(shift_logits.view(-1, vocab_size), shift_labels.view(-1))
            
            # Combined Loss (High Alpha for Action fidelity)
            alpha = 2.0
            
            # Handle case where action_loss is a tensor or float
            total_loss = text_loss + (alpha * action_loss)
            loss = total_loss

        return CausalLMOutputWithPast(
            loss=loss,
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )