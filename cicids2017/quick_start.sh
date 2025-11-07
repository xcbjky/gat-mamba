#!/bin/bash
# Quick Start Script for GAT-Mamba-GCSSM on CICIDS2017

set -e  # Exit on error

echo "=================================================="
echo "GAT-Mamba-GCSSM Quick Start"
echo "=================================================="

# Configuration
DATA_DIR="./data/cicids2017"
SAVE_DIR="./processed_data"
SAMPLE_SIZE=10000  # Use 10K samples for quick testing

echo ""
echo "Step 1: Checking dependencies..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch_geometric; print(f'PyG: {torch_geometric.__version__}')"
python -c "import mamba_ssm; print(f'Mamba: OK')"

echo ""
echo "Step 2: Checking data..."
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Data directory not found: $DATA_DIR"
    echo "Please download CICIDS2017 dataset and place CSV files in $DATA_DIR"
    echo "Download from: https://www.unb.ca/cic/datasets/ids-2017.html"
    exit 1
fi

CSV_COUNT=$(ls $DATA_DIR/*.csv 2>/dev/null | wc -l)
if [ $CSV_COUNT -eq 0 ]; then
    echo "ERROR: No CSV files found in $DATA_DIR"
    exit 1
fi
echo "Found $CSV_COUNT CSV files in $DATA_DIR"

echo ""
echo "Step 3: Training GC-SSM model (Quick Test with $SAMPLE_SIZE samples)..."
echo "This will take approximately 10-15 minutes..."

python train.py \
    --data_dir $DATA_DIR \
    --save_dir $SAVE_DIR \
    --gcssm_type gating \
    --task multiclass \
    --num_classes 15 \
    --hidden_dim 64 \
    --edge_dim 16 \
    --num_layers 1 \
    --num_heads 2 \
    --dropout 0.3 \
    --num_epochs 20 \
    --batch_size 32 \
    --learning_rate 1e-4 \
    --k_neighbors 5 \
    --seed 42 \
    --device cuda

echo ""
echo "=================================================="
echo "Quick Start Complete!"
echo "=================================================="
echo ""
echo "Results saved to:"
echo "  - Model: ./saved_models/gating/best_model.pt"
echo "  - Metrics: ./results/gating_results.json"
echo ""
echo "To train with full dataset, remove sample_size parameter"
echo "and increase num_epochs, hidden_dim, and num_layers."
echo ""
echo "Compare with baseline:"
echo "  python train.py --gcssm_type baseline"
echo ""
echo "Try LoRA version:"
echo "  python train.py --gcssm_type lora --lora_rank 8"
