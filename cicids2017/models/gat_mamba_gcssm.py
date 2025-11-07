"""
GAT-Mamba with Graph-Conditioned Selective Scan (GC-SSM)
For CICIDS2017 Network Intrusion Detection
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool
from .gc_ssm import GraphConditionedMambaBlock, LoRAConditionedMamba


class GATMambaGCSSM(nn.Module):
    """
    GAT-Mamba with Graph-Conditioned Selective Scan Mechanism
    for Network Intrusion Detection on CICIDS2017

    Architecture:
        1. Input feature projection
        2. Multiple GC-SSM layers (GAT + graph-conditioned Mamba)
        3. Graph-level pooling
        4. Classification head
    """
    def __init__(
        self,
        num_features,
        num_classes,
        hidden_dim=128,
        edge_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.3,
        gcssm_type='gating',
        mamba_d_state=16,
        mamba_d_conv=4,
        lora_rank=8,
        use_time_encoding=True,
        pooling='mean'
    ):
        """
        Args:
            num_features: Number of input node features
            num_classes: Number of output classes
            hidden_dim: Hidden dimension for node features
            edge_dim: Edge feature dimension
            num_layers: Number of GC-SSM layers
            num_heads: Number of attention heads in GAT
            dropout: Dropout rate
            gcssm_type: 'gating', 'lora', or 'both'
            mamba_d_state: Mamba state dimension
            mamba_d_conv: Mamba convolution size
            lora_rank: LoRA rank (if using LoRA)
            use_time_encoding: Whether to use time encoding
            pooling: 'mean', 'max', or 'concat'
        """
        super().__init__()

        self.num_features = num_features
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gcssm_type = gcssm_type
        self.pooling = pooling

        # Input projection
        self.input_projection = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Edge feature projection
        # Edge features: [edge_type, distance, rank]
        self.edge_projection = nn.Sequential(
            nn.Linear(3, edge_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # GC-SSM Layers
        self.layers = nn.ModuleList()

        for i in range(num_layers):
            if gcssm_type == 'gating':
                layer = GraphConditionedMambaBlock(
                    channels=hidden_dim,
                    edge_dim=edge_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    d_state=mamba_d_state,
                    d_conv=mamba_d_conv,
                    use_time_encoding=use_time_encoding
                )
            elif gcssm_type == 'lora':
                layer = LoRAConditionedMamba(
                    channels=hidden_dim,
                    edge_dim=edge_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    d_state=mamba_d_state,
                    d_conv=mamba_d_conv,
                    lora_rank=lora_rank
                )
            elif gcssm_type == 'both':
                # Use alternating gating and LoRA layers
                if i % 2 == 0:
                    layer = GraphConditionedMambaBlock(
                        channels=hidden_dim,
                        edge_dim=edge_dim,
                        num_heads=num_heads,
                        dropout=dropout,
                        d_state=mamba_d_state,
                        d_conv=mamba_d_conv,
                        use_time_encoding=use_time_encoding
                    )
                else:
                    layer = LoRAConditionedMamba(
                        channels=hidden_dim,
                        edge_dim=edge_dim,
                        num_heads=num_heads,
                        dropout=dropout,
                        d_state=mamba_d_state,
                        d_conv=mamba_d_conv,
                        lora_rank=lora_rank
                    )
            else:
                raise ValueError(f"Unknown gcssm_type: {gcssm_type}")

            self.layers.append(layer)

        # Graph-level pooling
        pool_dim = hidden_dim
        if pooling == 'concat':
            pool_dim = hidden_dim * 2  # Concatenate mean and max

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(pool_dim, pool_dim // 2),
            nn.LayerNorm(pool_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(pool_dim // 2, pool_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(pool_dim // 4, num_classes)
        )

    def forward(self, data):
        """
        Forward pass

        Args:
            data: PyG Data object with:
                - x: Node features [N, num_features]
                - edge_index: Edge indices [2, E]
                - edge_attr: Edge attributes [E, 3]
                - batch: Batch assignment [N]

        Returns:
            logits: Class logits [batch_size, num_classes]
            embeddings: Graph embeddings [batch_size, hidden_dim]
        """
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # Project input features
        x = self.input_projection(x)

        # Project edge features
        if edge_attr is not None:
            edge_attr = self.edge_projection(edge_attr)

        # Pass through GC-SSM layers
        for i, layer in enumerate(self.layers):
            if isinstance(layer, GraphConditionedMambaBlock):
                # Gating version supports time encoding
                x = layer(x, edge_index, edge_attr, batch, time_deltas=None)
            else:
                # LoRA version
                x = layer(x, edge_index, edge_attr, batch)

            x = F.relu(x)

        # Graph-level pooling
        if self.pooling == 'mean':
            graph_embedding = global_mean_pool(x, batch)
        elif self.pooling == 'max':
            graph_embedding = global_max_pool(x, batch)
        elif self.pooling == 'concat':
            mean_pool = global_mean_pool(x, batch)
            max_pool = global_max_pool(x, batch)
            graph_embedding = torch.cat([mean_pool, max_pool], dim=-1)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        # Classification
        logits = self.classifier(graph_embedding)

        return logits, graph_embedding


class BaselineGATMamba(nn.Module):
    """
    Baseline GAT-Mamba without GC-SSM (simple addition)
    For comparison purposes
    """
    def __init__(
        self,
        num_features,
        num_classes,
        hidden_dim=128,
        edge_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.3
    ):
        super().__init__()

        from torch_geometric.nn import GATConv
        from mamba_ssm import Mamba
        from torch_geometric.utils import to_dense_batch

        self.num_layers = num_layers

        # Input projection
        self.input_projection = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Edge projection
        self.edge_projection = nn.Sequential(
            nn.Linear(3, edge_dim),
            nn.ReLU()
        )

        # GAT and Mamba layers
        self.gat_layers = nn.ModuleList()
        self.mamba_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.gat_layers.append(
                GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                        dropout=dropout, edge_dim=edge_dim)
            )
            self.mamba_layers.append(
                Mamba(d_model=hidden_dim, d_state=16, d_conv=4, expand=2)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, data):
        from torch_geometric.utils import to_dense_batch

        x = self.input_projection(data.x)
        edge_attr = self.edge_projection(data.edge_attr)

        for i in range(self.num_layers):
            # GAT
            h_gat = self.gat_layers[i](x, data.edge_index, edge_attr=edge_attr)

            # Mamba
            x_dense, mask = to_dense_batch(x, data.batch)
            h_mamba = self.mamba_layers[i](x_dense)
            h_mamba = h_mamba[mask]

            # Simple addition (no graph conditioning)
            x = h_gat + h_mamba
            x = self.norms[i](x)
            x = F.relu(x)

        # Pooling and classification
        graph_emb = global_mean_pool(x, data.batch)
        logits = self.classifier(graph_emb)

        return logits, graph_emb


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("Testing GAT-Mamba-GCSSM model...")

    # Test configuration
    num_features = 78  # CICIDS2017 has 78 features
    num_classes = 15
    batch_size = 4
    num_nodes_per_graph = 50

    # Create dummy data
    x = torch.randn(batch_size * num_nodes_per_graph, num_features)
    edge_index = torch.randint(0, batch_size * num_nodes_per_graph,
                               (2, num_nodes_per_graph * 8))
    edge_attr = torch.randn(edge_index.shape[1], 3)
    batch = torch.repeat_interleave(torch.arange(batch_size), num_nodes_per_graph)

    from torch_geometric.data import Data
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)

    # Test GC-SSM model
    print("\n1. Testing GATMambaGCSSM (Gating)...")
    model_gating = GATMambaGCSSM(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=128,
        num_layers=2,
        gcssm_type='gating'
    )
    print(f"   Parameters: {count_parameters(model_gating):,}")

    logits, emb = model_gating(data)
    print(f"   Output shape: {logits.shape} (expected: [{batch_size}, {num_classes}])")
    print(f"   Embedding shape: {emb.shape}")

    # Test LoRA version
    print("\n2. Testing GATMambaGCSSM (LoRA)...")
    model_lora = GATMambaGCSSM(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=128,
        num_layers=2,
        gcssm_type='lora'
    )
    print(f"   Parameters: {count_parameters(model_lora):,}")

    logits, emb = model_lora(data)
    print(f"   Output shape: {logits.shape}")

    # Test baseline
    print("\n3. Testing Baseline GAT-Mamba...")
    model_baseline = BaselineGATMamba(
        num_features=num_features,
        num_classes=num_classes,
        hidden_dim=128,
        num_layers=2
    )
    print(f"   Parameters: {count_parameters(model_baseline):,}")

    logits, emb = model_baseline(data)
    print(f"   Output shape: {logits.shape}")

    print("\nAll models working correctly! ✓")
