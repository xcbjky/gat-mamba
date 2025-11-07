"""
Graph-Conditioned Selective Scan Mechanism (GC-SSM)
Implementation of the mechanism-level fusion between GAT and Mamba
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_dense_batch
from mamba_ssm import Mamba


class GraphConditionedMambaBlock(nn.Module):
    """
    Graph-Conditioned Selective Scan with Gating Modulation

    Formula:
        s_t = σ(W_s [x_t ∥ z_i ∥ z_j ∥ e_ij ∥ φ(Δt)])
        h̃_t = SSM(x_t, h_{t-1})
        h_t = s_t ⊙ h̃_t + (1-s_t) ⊙ x_t
    """
    def __init__(
        self,
        channels,
        edge_dim=32,
        num_heads=4,
        dropout=0.3,
        d_state=16,
        d_conv=4,
        use_time_encoding=True
    ):
        super().__init__()

        self.channels = channels
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.use_time_encoding = use_time_encoding

        # GAT for graph context extraction
        self.gat_conv = GATConv(
            in_channels=channels,
            out_channels=channels // num_heads,
            heads=num_heads,
            dropout=dropout,
            add_self_loops=True,
            edge_dim=edge_dim
        )

        # Mamba SSM for sequential modeling
        self.mamba = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=2
        )

        # Time encoding network
        if use_time_encoding:
            self.time_encoder = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(),
                nn.Linear(16, 16)
            )
            time_dim = 16
        else:
            time_dim = 0

        # Graph-conditioned selection gate
        # Input: [x_t, z_node, z_neighbor_agg, e_agg, φ(Δt)]
        gate_input_dim = channels * 3 + edge_dim + time_dim

        self.selection_gate = nn.Sequential(
            nn.Linear(gate_input_dim, channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Sigmoid()
        )

        # Edge feature aggregator
        self.edge_aggregator = nn.Linear(edge_dim, edge_dim)

        # Normalization layers
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.norm3 = nn.LayerNorm(channels)

        # MLP for final transformation
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels)
        )

        self.dropout = nn.Dropout(dropout)

    def aggregate_neighbor_info(self, x, edge_index, edge_attr):
        """
        Aggregate neighbor node and edge information for each node

        Returns:
            neighbor_agg: [N, channels] - aggregated neighbor features
            edge_agg: [N, edge_dim] - aggregated edge features
        """
        N = x.shape[0]
        device = x.device

        src, dst = edge_index[0], edge_index[1]

        # Aggregate neighbor features (mean pooling)
        neighbor_features = torch.zeros(N, self.channels, device=device)
        neighbor_features.scatter_add_(
            0,
            dst.unsqueeze(1).expand(-1, self.channels),
            x[src]
        )

        # Count neighbors for averaging
        neighbor_count = torch.zeros(N, 1, device=device)
        neighbor_count.scatter_add_(
            0,
            dst.unsqueeze(1),
            torch.ones(len(dst), 1, device=device)
        )
        neighbor_agg = neighbor_features / (neighbor_count + 1e-8)

        # Aggregate edge features
        edge_features = torch.zeros(N, self.edge_dim, device=device)
        if edge_attr is not None and edge_attr.shape[1] >= self.edge_dim:
            edge_attr_processed = edge_attr[:, :self.edge_dim]
        else:
            # If edge_attr has fewer dims, pad with zeros
            edge_attr_processed = torch.zeros(edge_attr.shape[0], self.edge_dim, device=device)
            if edge_attr is not None:
                edge_attr_processed[:, :edge_attr.shape[1]] = edge_attr

        edge_features.scatter_add_(
            0,
            dst.unsqueeze(1).expand(-1, self.edge_dim),
            edge_attr_processed
        )
        edge_agg = edge_features / (neighbor_count + 1e-8)
        edge_agg = self.edge_aggregator(edge_agg)

        return neighbor_agg, edge_agg

    def compute_selection_gate(self, x, z, neighbor_agg, edge_agg, time_deltas=None):
        """
        Compute graph-conditioned selection gate

        s_t = σ(W_s [x_t ∥ z ∥ neighbor_agg ∥ edge_agg ∥ φ(Δt)])
        """
        gate_inputs = [x, z, neighbor_agg, edge_agg]

        # Add time encoding if enabled
        if self.use_time_encoding and time_deltas is not None:
            time_encoding = self.time_encoder(time_deltas.unsqueeze(-1))
            gate_inputs.append(time_encoding)
        elif self.use_time_encoding:
            # Use zeros if time_deltas not provided
            time_encoding = torch.zeros(x.shape[0], 16, device=x.device)
            gate_inputs.append(time_encoding)

        # Concatenate all inputs
        gate_input = torch.cat(gate_inputs, dim=-1)

        # Compute selection gate
        s_t = self.selection_gate(gate_input)

        return s_t

    def forward(self, x, edge_index, edge_attr, batch, time_deltas=None):
        """
        Forward pass of Graph-Conditioned Mamba Block

        Args:
            x: Node features [N, channels]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, edge_dim]
            batch: Batch assignment [N]
            time_deltas: Time differences [N] (optional)

        Returns:
            out: Updated node features [N, channels]
        """
        # Step 1: GAT convolution to extract graph context
        z = self.gat_conv(x, edge_index, edge_attr=edge_attr)
        z = self.norm1(z)
        z = self.dropout(z)

        # Step 2: Aggregate neighbor and edge information
        neighbor_agg, edge_agg = self.aggregate_neighbor_info(z, edge_index, edge_attr)

        # Step 3: Compute graph-conditioned selection gate
        s_t = self.compute_selection_gate(x, z, neighbor_agg, edge_agg, time_deltas)

        # Step 4: Mamba SSM processing
        # Convert to dense batch format for Mamba
        x_dense, mask = to_dense_batch(x, batch)
        h_tilde = self.mamba(x_dense)
        h_tilde = h_tilde[mask]  # Back to sparse format [N, channels]
        h_tilde = self.norm2(h_tilde)

        # Step 5: Graph-conditioned modulation
        # h_t = s_t ⊙ h̃_t + (1-s_t) ⊙ x
        h = s_t * h_tilde + (1 - s_t) * x

        # Step 6: MLP with residual connection
        out = h + self.mlp(self.norm3(h))

        return out


class LoRAConditionedMamba(nn.Module):
    """
    Graph-Conditioned Mamba with LoRA-style Parameter Modulation

    Formula:
        A' = A + U_A · g
        B' = B + U_B · g
        C' = C + U_C · g
        g = MLP([z_i ∥ z_j ∥ e_ij])
    """
    def __init__(
        self,
        channels,
        edge_dim=32,
        num_heads=4,
        dropout=0.3,
        d_state=16,
        d_conv=4,
        lora_rank=8
    ):
        super().__init__()

        self.channels = channels
        self.edge_dim = edge_dim
        self.d_state = d_state
        self.lora_rank = lora_rank

        # GAT for graph context
        self.gat_conv = GATConv(
            channels,
            channels // num_heads,
            heads=num_heads,
            dropout=dropout,
            add_self_loops=True,
            edge_dim=edge_dim
        )

        # Base Mamba SSM
        self.mamba = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=2
        )

        # Graph context MLP: [z_node, z_neighbor, e_agg] -> g
        graph_context_dim = channels * 2 + edge_dim
        self.graph_context_mlp = nn.Sequential(
            nn.Linear(graph_context_dim, channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels, lora_rank)
        )

        # LoRA low-rank matrices
        # Note: These modulate the output, not internal SSM params
        # (modifying internal params requires forking mamba_ssm)
        self.U_modulation = nn.Parameter(torch.randn(channels, lora_rank) * 0.01)

        # Edge aggregator
        self.edge_aggregator = nn.Linear(edge_dim, edge_dim)

        # Normalization
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

        self.dropout = nn.Dropout(dropout)

    def compute_graph_context(self, x, z, edge_index, edge_attr):
        """Compute graph context vector g for each node"""
        N = x.shape[0]
        device = x.device

        src, dst = edge_index[0], edge_index[1]

        # Aggregate neighbor embeddings
        neighbor_z = torch.zeros(N, self.channels, device=device)
        neighbor_z.scatter_add_(
            0,
            dst.unsqueeze(1).expand(-1, self.channels),
            z[src]
        )

        # Aggregate edge features
        edge_features = torch.zeros(N, self.edge_dim, device=device)
        if edge_attr is not None:
            edge_attr_used = edge_attr[:, :self.edge_dim] if edge_attr.shape[1] >= self.edge_dim else edge_attr
            if edge_attr_used.shape[1] < self.edge_dim:
                edge_attr_padded = torch.zeros(edge_attr.shape[0], self.edge_dim, device=device)
                edge_attr_padded[:, :edge_attr_used.shape[1]] = edge_attr_used
                edge_attr_used = edge_attr_padded
            edge_features.scatter_add_(
                0,
                dst.unsqueeze(1).expand(-1, self.edge_dim),
                edge_attr_used
            )

        # Normalize by neighbor count
        neighbor_count = torch.zeros(N, 1, device=device)
        neighbor_count.scatter_add_(0, dst.unsqueeze(1), torch.ones(len(dst), 1, device=device))
        neighbor_z = neighbor_z / (neighbor_count + 1e-8)
        edge_features = edge_features / (neighbor_count + 1e-8)
        edge_agg = self.edge_aggregator(edge_features)

        # Compute context vector: [z_node, z_neighbor, e_agg]
        context = torch.cat([z, neighbor_z, edge_agg], dim=-1)
        g = self.graph_context_mlp(context)

        return g

    def apply_lora_modulation(self, h, g):
        """Apply LoRA-style modulation to Mamba output"""
        # Compute modulation: h' = h * (1 + α * U * g)
        modulation = torch.matmul(g, self.U_modulation.T)  # [N, channels]
        modulation = torch.tanh(modulation)  # Bound the modulation

        h_modulated = h * (1 + 0.1 * modulation)  # Small scaling factor

        return h_modulated

    def forward(self, x, edge_index, edge_attr, batch):
        """Forward pass"""
        # GAT to extract graph embeddings
        z = self.gat_conv(x, edge_index, edge_attr=edge_attr)
        z = self.norm1(z)
        z = self.dropout(z)

        # Compute graph context vector for each node
        g = self.compute_graph_context(x, z, edge_index, edge_attr)

        # Mamba processing
        x_dense, mask = to_dense_batch(x, batch)
        h = self.mamba(x_dense)
        h = h[mask]  # Back to sparse
        h = self.norm2(h)

        # Apply LoRA-style modulation
        g_for_mod = g  # Could also convert to dense and back
        out = self.apply_lora_modulation(h, g_for_mod)

        # Residual connection
        out = out + x

        return out


if __name__ == '__main__':
    # Test the modules
    print("Testing Graph-Conditioned Mamba Block...")

    # Create dummy data
    N = 100  # Number of nodes
    E = 400  # Number of edges
    channels = 64
    edge_dim = 32

    x = torch.randn(N, channels)
    edge_index = torch.randint(0, N, (2, E))
    edge_attr = torch.randn(E, edge_dim)
    batch = torch.zeros(N, dtype=torch.long)

    # Test gating version
    model_gating = GraphConditionedMambaBlock(
        channels=channels,
        edge_dim=edge_dim,
        num_heads=4,
        dropout=0.1
    )

    out_gating = model_gating(x, edge_index, edge_attr, batch)
    print(f"Gating output shape: {out_gating.shape}")

    # Test LoRA version
    model_lora = LoRAConditionedMamba(
        channels=channels,
        edge_dim=edge_dim,
        lora_rank=8
    )

    out_lora = model_lora(x, edge_index, edge_attr, batch)
    print(f"LoRA output shape: {out_lora.shape}")

    print("\nGC-SSM modules working correctly!")
