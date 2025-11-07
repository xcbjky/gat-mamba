"""
Configuration file for CICIDS2017 GAT-Mamba-GCSSM implementation
"""
import argparse

def get_config():
    parser = argparse.ArgumentParser(description='GAT-Mamba-GCSSM for CICIDS2017')

    # Data settings
    parser.add_argument('--data_dir', type=str, default='./data/cicids2017',
                        help='Path to CICIDS2017 CSV files')
    parser.add_argument('--save_dir', type=str, default='./processed_data',
                        help='Directory to save processed graph data')
    parser.add_argument('--graph_type', type=str, default='temporal',
                        choices=['temporal', 'spatial', 'hybrid'],
                        help='Type of graph construction')
    parser.add_argument('--time_window', type=int, default=60,
                        help='Time window in seconds for temporal graphs')
    parser.add_argument('--k_neighbors', type=int, default=8,
                        help='Number of neighbors for k-NN graph')

    # Model architecture
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension for node features')
    parser.add_argument('--edge_dim', type=int, default=32,
                        help='Edge embedding dimension')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='Number of GAT-Mamba-GCSSM layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads in GAT')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')

    # GC-SSM specific
    parser.add_argument('--gcssm_type', type=str, default='gating',
                        choices=['gating', 'lora', 'both'],
                        help='Type of GC-SSM: gating modulation or LoRA')
    parser.add_argument('--mamba_d_state', type=int, default=16,
                        help='Mamba state dimension')
    parser.add_argument('--mamba_d_conv', type=int, default=4,
                        help='Mamba convolution kernel size')
    parser.add_argument('--lora_rank', type=int, default=8,
                        help='LoRA rank for parameter modulation')
    parser.add_argument('--use_time_encoding', type=bool, default=True,
                        help='Use time delta encoding in GC-SSM')

    # Training settings
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--early_stopping', type=int, default=10,
                        help='Early stopping patience')

    # Task settings
    parser.add_argument('--task', type=str, default='multiclass',
                        choices=['binary', 'multiclass'],
                        help='Binary (Benign vs Attack) or Multiclass classification')
    parser.add_argument('--num_classes', type=int, default=15,
                        help='Number of classes (15 for full CICIDS2017)')

    # Experiment settings
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device: cuda or cpu')
    parser.add_argument('--save_model', type=bool, default=True,
                        help='Save best model')
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Log interval in batches')

    return parser

def print_config(args):
    """Print configuration"""
    print("\n" + "="*50)
    print("GAT-Mamba-GCSSM Configuration")
    print("="*50)
    for arg in vars(args):
        print(f"{arg:.<30} {getattr(args, arg)}")
    print("="*50 + "\n")
