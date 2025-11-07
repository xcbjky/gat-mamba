# GAT-Mamba-GCSSM for CICIDS2017 Network Intrusion Detection

## 📖 Overview

This project implements **GAT-Mamba with Graph-Conditioned Selective Scan Mechanism (GC-SSM)** for network intrusion detection on the CICIDS2017 dataset. The implementation combines:

- **GAT (Graph Attention Network)**: Captures network topology and local relationships
- **Mamba (State Space Model)**: Models temporal sequences efficiently
- **GC-SSM**: Novel mechanism-level fusion where graph context modulates Mamba's state transitions

## 🔑 Key Innovation: Graph-Conditioned Selective Scan (GC-SSM)

Unlike simple feature concatenation or addition, GC-SSM implements **mechanism-level fusion**:

### Gating Modulation
```
s_t = σ(W_s [x_t ∥ z_i ∥ z_j ∥ e_ij ∥ φ(Δt)])
h̃_t = SSM(x_t, h_{t-1})
h_t = s_t ⊙ h̃_t + (1-s_t) ⊙ h_{t-1}
```

### LoRA-style Parameter Modulation
```
A' = A + U_A · g
B' = B + U_B · g
C' = C + U_C · g
g = MLP([z_i ∥ z_j ∥ e_ij])
```

**Key Idea**: Topological information from GAT guides how Mamba reads/writes to its memory, rather than just combining features post-hoc.

## 📁 Project Structure

```
cicids2017/
├── configs/
│   └── config.py                 # Configuration settings
├── models/
│   ├── __init__.py
│   ├── gc_ssm.py                # GC-SSM implementation
│   └── gat_mamba_gcssm.py       # Main model
├── utils/
│   ├── preprocess.py            # Data preprocessing
│   └── graph_builder.py         # Graph construction
├── train.py                      # Training script
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install torch torchvision torchaudio
pip install torch-geometric torch-scatter torch-sparse
pip install mamba-ssm==1.2.0.post1 causal-conv1d==1.0.2
pip install scikit-learn pandas numpy tqdm
```

### 2. Prepare CICIDS2017 Dataset

Download CICIDS2017 from:
- Official: https://www.unb.ca/cic/datasets/ids-2017.html
- Kaggle: https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset

Place CSV files in `./data/cicids2017/`:
```
./data/cicids2017/
├── Monday-WorkingHours.pcap_ISCX.csv
├── Tuesday-WorkingHours.pcap_ISCX.csv
├── Wednesday-workingHours.pcap_ISCX.csv
├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
├── Friday-WorkingHours-Morning.pcap_ISCX.csv
└── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

### 3. Train Model

#### Quick Test (10K samples)
```bash
cd cicids2017
python train.py \
    --data_dir ./data/cicids2017 \
    --save_dir ./processed_data \
    --gcssm_type gating \
    --hidden_dim 128 \
    --num_layers 2 \
    --num_epochs 50 \
    --batch_size 32 \
    --learning_rate 1e-4
```

#### Full Training
```bash
python train.py \
    --data_dir ./data/cicids2017 \
    --save_dir ./processed_data \
    --gcssm_type gating \
    --task multiclass \
    --num_classes 15 \
    --hidden_dim 128 \
    --num_layers 2 \
    --num_heads 4 \
    --num_epochs 100 \
    --learning_rate 1e-4
```

## 🔬 Model Variants

### 1. GC-SSM with Gating (Recommended)
```bash
python train.py --gcssm_type gating
```
Uses selection gates conditioned on graph context to modulate Mamba outputs.

### 2. GC-SSM with LoRA
```bash
python train.py --gcssm_type lora --lora_rank 8
```
Low-rank parameter modulation inspired by LoRA.

### 3. Hybrid (Both)
```bash
python train.py --gcssm_type both
```
Alternates between gating and LoRA layers.

### 4. Baseline (for comparison)
```bash
python train.py --gcssm_type baseline
```
Simple GAT + Mamba addition without GC-SSM.

## ⚙️ Configuration

Key hyperparameters in `configs/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hidden_dim` | 128 | Hidden dimension for node features |
| `edge_dim` | 32 | Edge embedding dimension |
| `num_layers` | 2 | Number of GC-SSM layers |
| `num_heads` | 4 | GAT attention heads |
| `mamba_d_state` | 16 | Mamba state dimension |
| `mamba_d_conv` | 4 | Mamba convolution size |
| `lora_rank` | 8 | LoRA rank |
| `k_neighbors` | 8 | k-NN graph neighbors |
| `dropout` | 0.3 | Dropout rate |
| `learning_rate` | 1e-4 | Learning rate |

## 📊 CICIDS2017 Dataset Details

### Features
- **78 numerical features** extracted using CICFlowMeter
- Flow duration, packet statistics, flags, protocols, etc.

### Attack Types (15 classes)
0. BENIGN
1. FTP-Patator
2. SSH-Patator
3. DoS Slowloris
4. DoS Slowhttptest
5. DoS Hulk
6. DoS GoldenEye
7. Heartbleed
8. Web Attack – Brute Force
9. Web Attack – XSS
10. Web Attack – Sql Injection
11. Infiltration
12. Bot
13. PortScan
14. DDoS

### Data Statistics
- **~2.8M network flows** over 5 days
- Highly imbalanced (majority benign)
- Real-world network traffic patterns

## 🎯 Graph Construction Strategy

### Nodes
Each network flow is represented as a node with:
- 78-dim flow features
- Flow metadata (IPs, ports, timestamps)

### Edges
k-NN graph based on feature similarity:
- k=8 nearest neighbors
- Edge features: [edge_type, distance, neighbor_rank]

### Edge Types
Categorical encoding based on source/destination attack labels:
```python
edge_type = src_label * num_classes + dst_label
```
This captures attack propagation patterns.

## 📈 Expected Results

Based on similar architectures on CICIDS2017:

| Metric | Binary | Multiclass |
|--------|--------|------------|
| Accuracy | 98-99% | 95-97% |
| F1-Score | 97-98% | 93-95% |
| Precision | 97-99% | 94-96% |
| Recall | 96-98% | 92-95% |

GC-SSM should improve upon baseline GAT-Mamba by 1-3% in F1-score.

## 🔍 Evaluation Metrics

The training script reports:
- **Accuracy**: Overall classification accuracy
- **Precision/Recall/F1**: Weighted averages
- **Confusion Matrix**: Per-class performance
- **Training curves**: Loss and accuracy over epochs

Results are saved to:
- `./saved_models/{gcssm_type}/best_model.pt`
- `./results/{gcssm_type}_results.json`

## 🛠️ Advanced Usage

### Preprocessing Only
```python
from utils.preprocess import CICIDS2017Preprocessor

preprocessor = CICIDS2017Preprocessor(
    data_dir='./data/cicids2017',
    save_dir='./processed_data'
)

data = preprocessor.preprocess_full_pipeline(
    task='multiclass',
    test_size=0.2,
    sample_size=10000  # For quick testing
)
```

### Graph Construction Only
```python
from utils.graph_builder import create_graph_datasets
from utils.preprocess import load_processed_data

processed_data = load_processed_data('./processed_data', 'multiclass')

train_dataset, test_dataset = create_graph_datasets(
    processed_data=processed_data,
    save_dir='./graph_data',
    k_neighbors=8
)
```

### Model Inference
```python
import torch
from models import GATMambaGCSSM

# Load model
checkpoint = torch.load('./saved_models/gating/best_model.pt')
model = GATMambaGCSSM(**checkpoint['args'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Inference
with torch.no_grad():
    logits, embeddings = model(graph_data)
    predictions = logits.argmax(dim=1)
```

## 📚 Related Work

### GATransformer (Electronics, 2025)
- Paper: "GATransformer: A Network Threat Detection Method Based on Graph-Sequence Enhanced Transformer"
- DOI: 10.3390/electronics14193807
- Approach: Cross-attention fusion of graph and sequence features

### Our Contribution
GC-SSM differs by:
1. Using Mamba (linear complexity) instead of Transformer (quadratic)
2. Mechanism-level fusion vs attention-based fusion
3. Explicit graph conditioning of state transitions

## 🐛 Troubleshooting

### Out of Memory
- Reduce `hidden_dim` (128 → 64)
- Reduce `num_layers` (2 → 1)
- Use gradient checkpointing (coming soon)

### Slow Training
- Use smaller `k_neighbors` (8 → 4)
- Sample data with `sample_size` parameter
- Enable mixed precision training (coming soon)

### Poor Performance
- Check class imbalance (use weighted loss)
- Increase model capacity (`hidden_dim`, `num_layers`)
- Tune learning rate and dropout

## 📝 Citation

If you use this code, please cite:

```bibtex
@misc{gatmambagcssm2025,
  title={GAT-Mamba with Graph-Conditioned Selective Scan for Network Intrusion Detection},
  author={Your Name},
  year={2025},
  howpublished={\url{https://github.com/yourusername/gat-mamba}},
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- CICIDS2017 dataset from Canadian Institute for Cybersecurity
- Mamba implementation: https://github.com/state-spaces/mamba
- PyTorch Geometric: https://pytorch-geometric.readthedocs.io/
- Original GAT-Mamba codebase for medical imaging

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com]
