# Vanilla Online DPO - Simplified from COPO

This directory contains a **vanilla online DPO** implementation, derived from COPO by removing count-based exploration while preserving the online response generation mechanism.

## Overview

**Online DPO** = Standard DPO + Online Response Generation

Unlike offline DPO which uses static preference datasets, this implementation:
1. Generates responses from the current policy at each iteration
2. Uses PairRM to rank and create dynamic preference pairs
3. Trains with standard DPO loss (no exploration bonus)

## Key Differences from COPO

| Component | COPO | Vanilla Online DPO |
|-----------|------|-------------------|
| **Trainer** | `COPOTrainer` with exploration | `OnlineDPOTrainer` (standard DPO) |
| **Loss Function** | DPO Loss + Count-based Exploration | DPO Loss only |
| **Parameters** | `alpha`, `beta`, `bonus_exponent` | `beta` only |
| **CFN Network** | Required (CountValueHead) | Not used |
| **Online Generation** | ✅ Yes | ✅ Yes |
| **PairRM Ranking** | ✅ Yes | ✅ Yes |

## Files Created

### 1. Core Implementation
- **`scripts/online_dpo_trainer.py`**: Simplified trainer extending TRL's DPOTrainer
  - Removes count-based exploration logic
  - Keeps support for `reference_response` field
  - Uses standard DPO loss: `-log(sigmoid(β * logratios))`

- **`scripts/run_online_dpo.py`**: Main training script
  - Loads models and datasets
  - Instantiates OnlineDPOTrainer
  - Handles iterative training loop

### 2. Configuration
- **`recipes/llama3-online-dpo/online_dpo_config_full.yaml`**: Training config
  - Removed: `alpha`, `bonus_exponent` (COPO-specific)
  - Kept: `beta` (standard DPO temperature)
  - All other hyperparameters preserved

- **`recipes/launch_llama3_online_dpo.sh`**: Launch script
  - Orchestrates multi-iteration training
  - Steps per iteration:
    1. Generate online responses with vLLM
    2. Rank with PairRM
    3. Train with Online DPO
    4. Merge LoRA adapters

### 3. Reused from COPO
- **`scripts/online_feedback.py`**: Response generation (unchanged)
- **`src/alignment/data.py`**: Data handling (unchanged)
- **`scripts/merge_model.py`**: Model merging (unchanged)

## Quick Start

### 1. Prerequisites

Same as COPO:
```bash
conda create -n rlhf python=3.10 && conda activate rlhf
cd COPO
python -m pip install .
python -m pip install flash-attn==2.3.6 --no-build-isolation
huggingface-cli login
```

### 2. Configuration

Edit `recipes/launch_llama3_online_dpo.sh`:
```bash
export HUGGINGFACE_API_KEY="your_token_here"
export WANDB_API_KEY="your_token_here"
export BASE_DIR="/path/to/COPO"
```

### 3. Training

```bash
cd COPO/recipes
bash launch_llama3_online_dpo.sh
```

## Training Pipeline

Each iteration consists of:

### Step 1: Online Response Generation
```bash
accelerate launch scripts/online_feedback.py \
    recipes/llama3-online-dpo/online_dpo_config_full.yaml \
    --model_name_or_path=<current_model>
```
- Generates responses from current policy using vLLM
- Creates 3 candidates: [current_response, existing_chosen, existing_rejected]
- Uses PairRM to rank all candidates
- Selects best as chosen, worst as rejected

### Step 2: Online DPO Training
```bash
accelerate launch scripts/run_online_dpo.py \
    recipes/llama3-online-dpo/online_dpo_config_full.yaml \
    --model_name_or_path=<current_model>
```
- Trains with standard DPO loss
- No exploration bonus (unlike COPO)
- Learns from dynamically generated preferences

### Step 3: Model Merging
```bash
python scripts/merge_model.py \
    --adapter_model_name=<output_dir>/final \
    --base_model_name=meta-llama/Meta-Llama-3-8B-Instruct
```

## Algorithm Details

### Standard DPO Loss

```python
π_θ = policy model
π_ref = reference model
β = temperature parameter

logits = β * (log π_θ(y_w|x) - log π_θ(y_l|x) - log π_ref(y_w|x) + log π_ref(y_l|x))
loss = -log(sigmoid(logits))
```

Where:
- `y_w`: chosen (preferred) response
- `y_l`: rejected (less preferred) response
- `x`: prompt

### Online Data Generation

At iteration `t`:
1. Generate response `y_t ~ π_θ_t(·|x)` for each prompt
2. Rank candidates: `[y_t, y_chosen, y_rejected]` using PairRM
3. Update preferences based on ranking
4. Train on new preference dataset

## Configuration Parameters

Key parameters in `online_dpo_config_full.yaml`:

```yaml
# Model
model_name_or_path: meta-llama/Meta-Llama-3-8B-Instruct

# Training
beta: 0.01                          # DPO temperature (lower = more conservative)
learning_rate: 5.0e-7               # Learning rate
num_train_epochs: 1                 # Epochs per iteration
per_device_train_batch_size: 1      # Batch size

# Sequence lengths
max_length: 1024                    # Max sequence length
max_prompt_length: 512              # Max prompt length

# Optimization
gradient_accumulation_steps: 4
gradient_checkpointing: true
bf16: true
```

## Comparison: COPO vs Online DPO

### COPO Loss (Original)
```python
loss = dpo_loss + alpha * exploration_loss

where:
  dpo_loss = -log(sigmoid(β * logratios))
  exploration_loss = -clip(exp(response_logratio), max=5.0) * count_reward * log π_θ(y|x)
  count_reward = (mean_square_flips)^bonus_exponent
```

### Online DPO Loss (Simplified)
```python
loss = dpo_loss

where:
  dpo_loss = -log(sigmoid(β * logratios))
```

**Key Insight**: Online DPO focuses purely on preference learning without additional exploration incentives, making it a cleaner baseline for online RLHF.

## Expected Behavior

### Advantages of Online Generation
1. **Dynamic preferences**: Adapts to current policy capabilities
2. **Self-improvement**: Each iteration builds on previous progress
3. **Distribution shift handling**: Naturally accounts for policy changes

### Compared to Offline DPO
- **Online DPO**: Preferences evolve with policy
- **Offline DPO**: Static preferences from initial data collection

## Monitoring Training

Weights & Biases logs include:
- `rewards/chosen`: Reward for chosen responses
- `rewards/rejected`: Reward for rejected responses
- `rewards/accuracies`: Preference accuracy (should increase)
- `rewards/margins`: Reward margins (should increase)
- `logps/chosen`: Log probabilities
- `logits/chosen`: Logit values

## Troubleshooting

### Common Issues

1. **Out of Memory**
   - Reduce `per_device_train_batch_size`
   - Increase `gradient_accumulation_steps`
   - Enable `gradient_checkpointing`

2. **PairRM Ranking Errors**
   - Check GPU memory during `online_feedback.py`
   - Adjust `gpu_memory_utilization` in the script

3. **Model Merging Fails**
   - Use adapter model directly if merge fails
   - Check base model compatibility

## Citation

If you use this vanilla online DPO implementation, please cite the original COPO paper:

```bibtex
@inproceedings{copo2024,
  title={Online Preference Alignment for Language Models via Count-based Exploration},
  author={...},
  booktitle={ICLR},
  year={2024}
}
```

And the DPO paper:

```bibtex
@article{rafailov2023direct,
  title={Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author={Rafailov, Rafael and Sharma, Archit and Mitchell, Eric and Ermon, Stefano and Manning, Christopher D and Finn, Chelsea},
  journal={NeurIPS},
  year={2023}
}
```

## Acknowledgments

This implementation is built upon:
- [COPO](https://github.com/...) for online response generation
- [The Alignment Handbook](https://github.com/huggingface/alignment-handbook) for infrastructure
- [TRL](https://github.com/huggingface/trl) for DPOTrainer base class
- [PairRM](https://huggingface.co/llm-blender/PairRM) for preference ranking