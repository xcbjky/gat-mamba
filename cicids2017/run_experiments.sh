#!/bin/bash
# Run experiments comparing different model variants

set -e

DATA_DIR="./data/cicids2017"
SAVE_DIR="./processed_data"
EPOCHS=50
HIDDEN=128
LAYERS=2

echo "=================================================="
echo "Running Comparative Experiments"
echo "=================================================="

# Experiment 1: Baseline (simple addition)
echo ""
echo "Experiment 1: Baseline GAT-Mamba (simple addition)"
python train.py \
    --data_dir $DATA_DIR \
    --save_dir $SAVE_DIR \
    --gcssm_type baseline \
    --hidden_dim $HIDDEN \
    --num_layers $LAYERS \
    --num_epochs $EPOCHS \
    --device cuda

# Experiment 2: GC-SSM with Gating
echo ""
echo "Experiment 2: GC-SSM with Gating Modulation"
python train.py \
    --data_dir $DATA_DIR \
    --save_dir $SAVE_DIR \
    --gcssm_type gating \
    --hidden_dim $HIDDEN \
    --num_layers $LAYERS \
    --num_epochs $EPOCHS \
    --use_time_encoding True \
    --device cuda

# Experiment 3: GC-SSM with LoRA
echo ""
echo "Experiment 3: GC-SSM with LoRA Parameter Modulation"
python train.py \
    --data_dir $DATA_DIR \
    --save_dir $SAVE_DIR \
    --gcssm_type lora \
    --hidden_dim $HIDDEN \
    --num_layers $LAYERS \
    --num_epochs $EPOCHS \
    --lora_rank 8 \
    --device cuda

# Experiment 4: Hybrid (Both)
echo ""
echo "Experiment 4: Hybrid GC-SSM (Gating + LoRA)"
python train.py \
    --data_dir $DATA_DIR \
    --save_dir $SAVE_DIR \
    --gcssm_type both \
    --hidden_dim $HIDDEN \
    --num_layers $LAYERS \
    --num_epochs $EPOCHS \
    --lora_rank 8 \
    --device cuda

echo ""
echo "=================================================="
echo "All Experiments Complete!"
echo "=================================================="
echo ""
echo "Results Summary:"
echo "  - Baseline:    ./results/baseline_results.json"
echo "  - Gating:      ./results/gating_results.json"
echo "  - LoRA:        ./results/lora_results.json"
echo "  - Hybrid:      ./results/both_results.json"
echo ""
echo "Compare results:"
echo "  python compare_results.py"
