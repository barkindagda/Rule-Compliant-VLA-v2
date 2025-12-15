# Rule-Compliant-VLA-for-Trustworthy-Autonomous-Driving-

This project fine-tunes a **Qwen3-VL** model to act as a VLA (Vision-Language-Action) agent for CARLA autonomous driving. 
It adds a continuous regression head (Action Head) to predict steering and throttle alongside textual reasoning.

## 📂 Project Structure
- `CARLA_Data/`: Raw collected data from CARLA.
- `Qwen3VL/`: Main code repository.
  - `modeling_qwen3_vla.py`: Custom architecture definition (Hybrid Qwen2 engine + Action Head).
  - `qwen-vl-finetune/`: Training scripts.

## 🚀 Quick Start

### 1. Prepare Data
Run the splitter to generate train/val/test sets.
```bash
cd Qwen3VL/qwen-vl-finetune/
python3 tools/split_dataset.py
