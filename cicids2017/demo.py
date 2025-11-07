"""
Demo script to test GAT-Mamba-GCSSM models
Tests model instantiation and forward pass with dummy data
"""
import sys
import torch
from torch_geometric.data import Data

# Add current directory to path
sys.path.insert(0, '.')

from models.gat_mamba_gcssm import GATMambaGCSSM, BaselineGATMamba, count_parameters


def create_dummy_graph(num_nodes=100, num_features=78, num_classes=15):
    """Create a dummy graph for testing"""
    print(f"Creating dummy graph with {num_nodes} nodes...")

    # Node features
    x = torch.randn(num_nodes, num_features)

    # Edges (k-NN graph with k=8)
    k = 8
    edges = []
    for i in range(num_nodes):
        for j in range(k):
            neighbor = (i + j + 1) % num_nodes
            edges.append([i, neighbor])

    edge_index = torch.tensor(edges, dtype=torch.long).t()

    # Edge attributes: [edge_type, distance, rank]
    edge_attr = torch.randn(edge_index.shape[1], 3)

    # Labels
    y = torch.randint(0, num_classes, (num_nodes,))

    # Batch (single graph)
    batch = torch.zeros(num_nodes, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, batch=batch)

    print(f"  Nodes: {data.num_nodes}")
    print(f"  Edges: {data.num_edges}")
    print(f"  Node features: {data.x.shape}")
    print(f"  Edge features: {data.edge_attr.shape}")

    return data


def test_model(model, data, model_name):
    """Test a model with dummy data"""
    print(f"\n{'='*60}")
    print(f"Testing {model_name}")
    print(f"{'='*60}")

    # Count parameters
    num_params = count_parameters(model)
    print(f"Parameters: {num_params:,}")

    # Forward pass
    model.eval()
    with torch.no_grad():
        logits, embeddings = model(data)

    print(f"Output logits shape: {logits.shape}")
    print(f"Graph embeddings shape: {embeddings.shape}")
    print(f"Predicted class: {logits.argmax(dim=1).item()}")
    print(f"Confidence: {torch.softmax(logits, dim=1).max().item():.4f}")

    print(f"✓ {model_name} working correctly!")

    return logits, embeddings


def main():
    print("\n" + "="*60)
    print("GAT-Mamba-GCSSM Demo")
    print("="*60)

    # Configuration
    num_features = 78  # CICIDS2017 features
    num_classes = 15   # CICIDS2017 classes
    hidden_dim = 64
    edge_dim = 16
    num_layers = 1
    num_heads = 2

    # Create dummy data
    data = create_dummy_graph(
        num_nodes=100,
        num_features=num_features,
        num_classes=num_classes
    )

    # Test 1: Baseline model
    print("\n" + "="*60)
    print("1. Testing Baseline GAT-Mamba")
    print("="*60)
    model_baseline = BaselineGATMamba(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        edge_dim=edge_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=0.1
    )
    test_model(model_baseline, data, "Baseline GAT-Mamba")

    # Test 2: GC-SSM with Gating
    print("\n" + "="*60)
    print("2. Testing GC-SSM (Gating)")
    print("="*60)
    model_gating = GATMambaGCSSM(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        edge_dim=edge_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=0.1,
        gcssm_type='gating',
        use_time_encoding=True
    )
    test_model(model_gating, data, "GC-SSM (Gating)")

    # Test 3: GC-SSM with LoRA
    print("\n" + "="*60)
    print("3. Testing GC-SSM (LoRA)")
    print("="*60)
    model_lora = GATMambaGCSSM(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        edge_dim=edge_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=0.1,
        gcssm_type='lora',
        lora_rank=8
    )
    test_model(model_lora, data, "GC-SSM (LoRA)")

    # Test 4: Hybrid
    print("\n" + "="*60)
    print("4. Testing GC-SSM (Hybrid)")
    print("="*60)
    model_hybrid = GATMambaGCSSM(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        edge_dim=edge_dim,
        num_layers=2,  # Need at least 2 layers for hybrid
        num_heads=num_heads,
        dropout=0.1,
        gcssm_type='both',
        lora_rank=8
    )
    test_model(model_hybrid, data, "GC-SSM (Hybrid)")

    # Summary
    print("\n" + "="*60)
    print("Demo Complete - All Models Working!")
    print("="*60)
    print("\nNext Steps:")
    print("1. Download CICIDS2017 dataset")
    print("2. Run: python train.py --data_dir ./data/cicids2017")
    print("3. Compare models: python compare_results.py")
    print("\nFor quick test:")
    print("  bash quick_start.sh")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
