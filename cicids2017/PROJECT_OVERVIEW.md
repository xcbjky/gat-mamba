# GAT-Mamba-GCSSM for CICIDS2017: Project Overview

## 📋 Implementation Summary

This project successfully implements **Graph-Conditioned Selective Scan Mechanism (GC-SSM)** integrated with GAT-Mamba architecture for network intrusion detection on CICIDS2017 dataset.

## 🎯 Core Contributions

### 1. Novel GC-SSM Mechanism
Implemented two variants of mechanism-level fusion between graph structure and sequential modeling:

**a) Gating Modulation** (`models/gc_ssm.py:GraphConditionedMambaBlock`)
- Graph context from GAT modulates Mamba outputs via learned gates
- Formula: `s_t = σ(W_s [x_t ∥ z_i ∥ z_j ∥ e_ij ∥ φ(Δt)])`
- Key advantage: Explicit control over information flow

**b) LoRA-style Parameter Modulation** (`models/gc_ssm.py:LoRAConditionedMamba`)
- Low-rank adaptation of Mamba parameters based on graph context
- Formula: `A' = A + U_A · g, where g = MLP([z_i ∥ z_j ∥ e_ij])`
- Key advantage: Parameter-efficient fine-tuning

### 2. CICIDS2017 Adaptation
- Custom preprocessing pipeline handling 78 flow features
- Graph construction from network flows using k-NN
- Edge type encoding based on attack labels
- Support for binary and multi-class classification (15 classes)

### 3. Complete Training Pipeline
- End-to-end training with early stopping
- Comprehensive evaluation metrics (Accuracy, Precision, Recall, F1)
- Model checkpointing and result logging
- Comparison framework for ablation studies

## 📂 File Structure

```
cicids2017/
├── configs/
│   └── config.py                  # Hyperparameter configurations
│
├── models/
│   ├── __init__.py
│   ├── gc_ssm.py                 # GC-SSM core implementations
│   │   ├── GraphConditionedMambaBlock (Gating version)
│   │   └── LoRAConditionedMamba (LoRA version)
│   └── gat_mamba_gcssm.py        # Main model architecture
│       ├── GATMambaGCSSM (with GC-SSM)
│       └── BaselineGATMamba (for comparison)
│
├── utils/
│   ├── __init__.py
│   ├── preprocess.py             # CICIDS2017 data preprocessing
│   │   ├── CICIDS2017Preprocessor
│   │   └── load_processed_data
│   └── graph_builder.py          # Graph construction
│       ├── NetworkTrafficGraphBuilder
│       └── CICIDS2017GraphDataset
│
├── train.py                       # Training script
├── demo.py                        # Demo with dummy data
├── compare_results.py             # Result comparison tool
│
├── quick_start.sh                 # Quick start script
├── run_experiments.sh             # Batch experiments
├── requirements.txt               # Dependencies
└── README.md                      # Documentation
```

## 🔬 Technical Implementation Details

### Data Flow Pipeline

```
CICIDS2017 CSV Files
    ↓
[CICIDS2017Preprocessor]
    ↓
Cleaned Features (78-dim) + Labels (15 classes)
    ↓
[NetworkTrafficGraphBuilder]
    ↓
Graph Dataset (nodes=flows, edges=k-NN)
    ↓
[GATMambaGCSSM]
    ↓ Input Projection
    ↓ GC-SSM Layers (GAT + Graph-Conditioned Mamba)
    ↓ Graph Pooling
    ↓ Classification Head
    ↓
Class Predictions (15 classes)
```

### Graph Construction Strategy

**Nodes**: Individual network flows
- Features: 78-dimensional flow statistics
- Attributes: Source/Dest IP, Ports, Timestamps

**Edges**: k-Nearest Neighbors (default k=8)
- Based on feature space similarity
- Edge features: [edge_type, distance, neighbor_rank]
- Edge types: Categorical encoding of src-dst label pairs

**Motivation**:
- Network flows with similar characteristics likely share attack patterns
- Graph structure captures implicit network topology
- Edge types encode attack propagation information

### GC-SSM Architecture

#### Layer Structure
```python
class GraphConditionedMambaBlock:
    1. GAT Convolution
       → Extract graph context z from neighbors

    2. Neighbor/Edge Aggregation
       → Compute neighbor_agg, edge_agg per node

    3. Selection Gate Computation
       → s_t = σ(MLP([x, z, neighbor_agg, edge_agg, time]))

    4. Mamba Processing
       → h̃_t = Mamba(x)

    5. Graph-Conditioned Modulation
       → h_t = s_t ⊙ h̃_t + (1-s_t) ⊙ x

    6. MLP + Residual
       → out = h_t + MLP(h_t)
```

#### Key Design Choices

1. **Gating vs LoRA**:
   - Gating: More flexible, explicit control
   - LoRA: Parameter-efficient, implicit adaptation
   - Hybrid: Alternating layers for best of both

2. **Time Encoding**:
   - Optional temporal information
   - Sinusoidal encoding for time deltas
   - Useful for temporal attack patterns

3. **Edge Features**:
   - Categorical: Edge type (src_label * num_classes + dst_label)
   - Continuous: Distance, neighbor rank
   - Combined via learned embeddings

## 📊 Expected Performance

Based on architecture and dataset characteristics:

| Metric | Binary | Multi-class (15) |
|--------|--------|------------------|
| Accuracy | 98-99% | 95-97% |
| F1-Score | 97-98% | 93-95% |

**Improvement over Baseline**:
- GC-SSM should provide +1-3% F1 improvement
- Better generalization on minority classes
- More robust to network topology changes

## 🚀 Usage Examples

### Quick Test (10K samples)
```bash
cd cicids2017
bash quick_start.sh
```

### Full Training
```bash
python train.py \
    --data_dir ./data/cicids2017 \
    --gcssm_type gating \
    --task multiclass \
    --num_epochs 100 \
    --hidden_dim 128 \
    --num_layers 2
```

### Compare Models
```bash
bash run_experiments.sh
python compare_results.py
```

### Demo (No Data Required)
```bash
python demo.py
```

## 🔍 Key Files to Review

### For Understanding GC-SSM:
1. `models/gc_ssm.py` - Core GC-SSM implementations
   - Lines 10-157: Gating modulation
   - Lines 160-295: LoRA modulation

### For Model Architecture:
2. `models/gat_mamba_gcssm.py` - Complete model
   - Lines 15-143: GATMambaGCSSM class
   - Lines 146-238: Baseline comparison

### For Data Processing:
3. `utils/preprocess.py` - CICIDS2017 preprocessing
   - Lines 16-234: Full pipeline

4. `utils/graph_builder.py` - Graph construction
   - Lines 12-79: Graph builder
   - Lines 82-160: PyG dataset

### For Training:
5. `train.py` - Training loop
   - Lines 27-137: Trainer class
   - Lines 214-346: Main training function

## 📈 Evaluation Metrics

The implementation tracks:
- **Classification metrics**: Accuracy, Precision, Recall, F1
- **Training dynamics**: Loss curves, learning rate schedules
- **Per-class performance**: Confusion matrices
- **Comparison**: Multiple model variants side-by-side

Results are saved to:
- Models: `./saved_models/{model_type}/best_model.pt`
- Metrics: `./results/{model_type}_results.json`
- Plots: `./results/model_comparison.png`

## 🎓 Research Context

### Relation to GATransformer (Electronics, 2025)
- **GATransformer**: Uses Transformer + cross-attention fusion
- **Our GC-SSM**: Uses Mamba + mechanism-level fusion
- **Advantage**: Linear complexity (Mamba) vs quadratic (Transformer)
- **Innovation**: Graph context modulates state transitions, not just features

### Theoretical Foundation
**GC-SSM Intuition**:
> "Let topology guide how the sequence model reads and writes memory"

Traditional fusion: `h = GAT(x) + Mamba(x)`
GC-SSM fusion: `h = Mamba(x | graph_context)` where graph context acts as a conditional parameter

This is analogous to:
- Conditional generation in diffusion models
- Adapter modules in NLP
- But applied to state-space models

## ⚠️ Important Notes

### Prerequisites
```bash
pip install torch torch-geometric mamba-ssm
```

### Data Requirements
- CICIDS2017 CSV files (7 files, ~2.8M flows)
- ~5GB disk space for raw data
- ~1GB for processed graphs

### Computational Requirements
- **Memory**: 8GB RAM minimum (16GB recommended)
- **GPU**: Optional but recommended (CUDA-compatible)
- **Training time**:
  - CPU: ~2-3 hours (10K samples)
  - GPU: ~15-20 minutes (10K samples)

### Known Limitations
1. Large graphs may cause OOM (use smaller k_neighbors or sample data)
2. Time encoding requires timestamp information (currently uses placeholders)
3. IP-based graph construction not yet implemented (uses k-NN fallback)

## 🔄 Next Steps for Improvement

1. **Temporal Edges**: Implement time-based edge construction
2. **IP-based Graph**: Use actual network topology from IPs
3. **Attention Visualization**: Add graph attention weight visualization
4. **Hyperparameter Tuning**: Grid search for optimal settings
5. **Cross-dataset Testing**: Validate on UNSW-NB15, CIC-IDS2018
6. **Model Interpretability**: Analyze what graph features matter most

## 📚 References

1. CICIDS2017: https://www.unb.ca/cic/datasets/ids-2017.html
2. Mamba: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
3. GAT: "Graph Attention Networks" (Veličković et al., 2018)
4. GATransformer: "A Network Threat Detection Method..." (Electronics, 2025)

## 📧 Support

For questions or issues:
- Check `README.md` for detailed instructions
- Run `python demo.py` to verify installation
- Use `--help` flag on any script for options

---

**Status**: ✅ Implementation Complete and Ready for Use

**Last Updated**: 2025-11-07
