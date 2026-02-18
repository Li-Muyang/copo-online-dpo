#!/bin/bash

# Environment variables - REPLACE THESE WITH YOUR ACTUAL KEYS
export HUGGINGFACE_API_KEY="xxxx"
export WANDB_API_KEY="xxxx"

# Base directory - REPLACE WITH YOUR ACTUAL PATH TO COPO ROOT
export BASE_DIR="/path/to/COPO"

# Model and dataset configuration
MODEL_NAME="meta-llama/Meta-Llama-3-8B-Instruct"
DATASET_NAME="HuggingFaceH4/ultrafeedback_binarized"

# Training configuration
NUM_ITERATIONS=3
CONFIG_FILE="${BASE_DIR}/recipes/llama3-online-dpo/online_dpo_config_full.yaml"

echo "=========================================="
echo "Vanilla Online DPO Training Pipeline"
echo "Model: ${MODEL_NAME}"
echo "Dataset: ${DATASET_NAME}"
echo "Number of iterations: ${NUM_ITERATIONS}"
echo "=========================================="

# Navigate to the base directory
cd ${BASE_DIR}

# Iteration loop for online DPO
for iter in $(seq 0 $((NUM_ITERATIONS-1))); do
    echo ""
    echo "=========================================="
    echo "Starting Iteration ${iter}"
    echo "=========================================="
    
    # Set model path for current iteration
    if [ ${iter} -eq 0 ]; then
        CURRENT_MODEL=${MODEL_NAME}
        DATASET_MIXER="{updated: ${DATASET_NAME}, original: ${DATASET_NAME}}"
    else
        PREV_ITER=$((iter-1))
        CURRENT_MODEL="${BASE_DIR}/data/OnlineDPO-Llama-3-8B-Instruct-iter-${PREV_ITER}/final"
        DATASET_MIXER="{updated: ${DATASET_NAME}_iter${iter}, original: ${DATASET_NAME}}"
    fi
    
    OUTPUT_DIR="${BASE_DIR}/data/OnlineDPO-Llama-3-8B-Instruct-iter-${iter}"
    
    echo "Current model: ${CURRENT_MODEL}"
    echo "Output directory: ${OUTPUT_DIR}"
    echo ""
    
    # Step 1: Generate online responses and create preference dataset
    echo "Step 1: Generating online responses with PairRM ranking..."
    ACCELERATE_LOG_LEVEL=info accelerate launch \
        --config_file ${BASE_DIR}/recipes/accelerate_configs/multi_gpu.yaml \
        --num_processes=2 \
        ${BASE_DIR}/scripts/online_feedback.py \
        ${CONFIG_FILE} \
        --model_name_or_path=${CURRENT_MODEL} \
        --dataset_mixer="${DATASET_MIXER}" \
        --output_dir=${OUTPUT_DIR}
    
    if [ $? -ne 0 ]; then
        echo "Error: Online feedback generation failed at iteration ${iter}"
        exit 1
    fi
    
    echo "Online responses generated successfully!"
    echo ""
    
    # Step 2: Train with Online DPO
    echo "Step 2: Training with Online DPO..."
    UPDATED_DATASET_MIXER="{updated: ${DATASET_NAME}_iter${iter}, original: ${DATASET_NAME}}"
    
    ACCELERATE_LOG_LEVEL=info accelerate launch \
        --config_file ${BASE_DIR}/recipes/accelerate_configs/multi_gpu.yaml \
        --num_processes=2 \
        ${BASE_DIR}/scripts/run_online_dpo.py \
        ${CONFIG_FILE} \
        --model_name_or_path=${CURRENT_MODEL} \
        --dataset_mixer="${UPDATED_DATASET_MIXER}" \
        --output_dir=${OUTPUT_DIR}
    
    if [ $? -ne 0 ]; then
        echo "Error: Online DPO training failed at iteration ${iter}"
        exit 1
    fi
    
    echo "Online DPO training completed successfully!"
    echo ""
    
    # Step 3: Merge LoRA adapters (if using LoRA)
    echo "Step 3: Merging model..."
    python ${BASE_DIR}/scripts/merge_model.py \
        --adapter_model_name=${OUTPUT_DIR}/final \
        --base_model_name=${MODEL_NAME} \
        --output_name=${OUTPUT_DIR}/merge
    
    if [ $? -ne 0 ]; then
        echo "Warning: Model merge failed at iteration ${iter}"
        echo "Continuing with adapter model..."
    else
        echo "Model merged successfully!"
    fi
    
    echo ""
    echo "=========================================="
    echo "Iteration ${iter} completed successfully!"
    echo "=========================================="
    echo ""
done

echo ""
echo "=========================================="
echo "All iterations completed!"
echo "Final model saved at: ${BASE_DIR}/data/OnlineDPO-Llama-3-8B-Instruct-iter-$((NUM_ITERATIONS-1))/merge"
echo "=========================================="