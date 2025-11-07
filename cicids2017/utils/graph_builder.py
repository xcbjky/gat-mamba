"""
Graph Construction for CICIDS2017 Network Traffic Data
"""
import torch
import numpy as np
from torch_geometric.data import Data, InMemoryDataset
from sklearn.neighbors import NearestNeighbors
from pathlib import Path
import pickle
from tqdm import tqdm


class NetworkTrafficGraphBuilder:
    """
    Build graph structures from network traffic data
    """
    def __init__(self, k_neighbors=8, time_window=60):
        """
        Args:
            k_neighbors: Number of nearest neighbors for k-NN graph
            time_window: Time window in seconds for temporal graphs
        """
        self.k_neighbors = k_neighbors
        self.time_window = time_window

    def build_knn_graph(self, features, k=None):
        """
        Build k-NN graph based on feature similarity

        Args:
            features: Node features [N, D]
            k: Number of neighbors (default: self.k_neighbors)

        Returns:
            edge_index: [2, E]
            edge_attr: [E, 2] (distance, rank)
        """
        k = k or self.k_neighbors
        N = features.shape[0]

        # Fit k-NN
        nbrs = NearestNeighbors(n_neighbors=min(k+1, N), algorithm='auto').fit(features)
        distances, indices = nbrs.kneighbors(features)

        # Build edge list
        edges = []
        edge_features = []

        for i in range(N):
            for j_idx, (neighbor, dist) in enumerate(zip(indices[i][1:], distances[i][1:])):
                # Skip self-loops
                if neighbor != i:
                    edges.append([i, neighbor])
                    # Edge features: [distance, neighbor_rank]
                    edge_features.append([dist, j_idx])

        edge_index = torch.tensor(edges, dtype=torch.long).t()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

        return edge_index, edge_attr

    def build_flow_graph(self, metadata, features):
        """
        Build graph based on network flow relationships (IP connections)

        Args:
            metadata: DataFrame with Source IP, Dest IP, etc.
            features: Node features for each flow

        Returns:
            edge_index, edge_attr
        """
        # This requires IP information in metadata
        # For now, fall back to k-NN if no metadata
        if metadata.empty:
            print("Warning: No metadata for flow graph, using k-NN instead")
            return self.build_knn_graph(features)

        # TODO: Implement IP-based graph construction
        # Group by IP pairs, create edges between flows with same src-dst
        return self.build_knn_graph(features)

    def add_temporal_edges(self, edge_index, edge_attr, timestamps, threshold=None):
        """
        Add temporal edges between flows close in time

        Args:
            edge_index: Existing edge index
            edge_attr: Existing edge attributes
            timestamps: Timestamp for each node
            threshold: Time threshold (default: self.time_window)

        Returns:
            Updated edge_index and edge_attr
        """
        threshold = threshold or self.time_window

        # TODO: Implement temporal edge addition
        # For now, return unchanged
        return edge_index, edge_attr

    def compute_edge_types(self, y, edge_index):
        """
        Compute edge types based on node labels
        For CICIDS2017: edge_type = src_label * num_classes + dst_label

        Args:
            y: Node labels [N]
            edge_index: Edge index [2, E]

        Returns:
            edge_types: [E] categorical edge types
        """
        num_classes = len(np.unique(y))
        src_labels = y[edge_index[0]]
        dst_labels = y[edge_index[1]]

        # Edge type encoding
        edge_types = src_labels * num_classes + dst_labels

        return torch.tensor(edge_types, dtype=torch.long)


class CICIDS2017GraphDataset(InMemoryDataset):
    """
    PyTorch Geometric Dataset for CICIDS2017
    """
    def __init__(self, root, processed_data, graph_builder, mode='train',
                 transform=None, pre_transform=None):
        """
        Args:
            root: Root directory
            processed_data: Dictionary from preprocessor
            graph_builder: NetworkTrafficGraphBuilder instance
            mode: 'train' or 'test'
        """
        self.processed_data = processed_data
        self.graph_builder = graph_builder
        self.mode = mode

        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [f'graph_data_{self.mode}.pt']

    def process(self):
        """
        Process data into graph format

        Strategy: Create one large graph with all flows as nodes
        - Nodes: Individual network flows
        - Edges: k-NN based on feature similarity
        - Node features: 78-dim flow features
        - Labels: Attack type
        """
        print(f"\nBuilding graph for {self.mode} set...")

        # Get data for this split
        if self.mode == 'train':
            X = self.processed_data['X_train']
            y = self.processed_data['y_train']
            metadata = self.processed_data['metadata_train']
        else:
            X = self.processed_data['X_test']
            y = self.processed_data['y_test']
            metadata = self.processed_data['metadata_test']

        # Convert to tensors
        x = torch.tensor(X, dtype=torch.float)
        y_tensor = torch.tensor(y, dtype=torch.long)

        print(f"  Nodes: {x.shape[0]}")
        print(f"  Node features: {x.shape[1]}")

        # Build graph structure
        print(f"  Building k-NN graph (k={self.graph_builder.k_neighbors})...")
        edge_index, edge_attr_continuous = self.graph_builder.build_knn_graph(X)

        print(f"  Edges: {edge_index.shape[1]}")

        # Compute edge types based on labels
        edge_types = self.graph_builder.compute_edge_types(y, edge_index)

        # Combine edge features: [edge_type, distance, rank]
        edge_attr = torch.cat([
            edge_types.unsqueeze(1).float(),
            edge_attr_continuous
        ], dim=1)

        print(f"  Edge features: {edge_attr.shape}")

        # Create graph data object
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y_tensor
        )

        # Save
        data_list = [data]
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

        print(f"  Saved to {self.processed_paths[0]}")


def create_graph_datasets(processed_data, save_dir, k_neighbors=8, time_window=60):
    """
    Create train and test graph datasets

    Args:
        processed_data: Dictionary from preprocessor
        save_dir: Directory to save graph datasets
        k_neighbors: Number of neighbors for k-NN
        time_window: Time window for temporal edges

    Returns:
        train_dataset, test_dataset
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Initialize graph builder
    graph_builder = NetworkTrafficGraphBuilder(
        k_neighbors=k_neighbors,
        time_window=time_window
    )

    # Create train dataset
    print("\n" + "="*60)
    print("Creating Training Graph Dataset")
    print("="*60)
    train_dataset = CICIDS2017GraphDataset(
        root=str(save_dir / 'train'),
        processed_data=processed_data,
        graph_builder=graph_builder,
        mode='train'
    )

    # Create test dataset
    print("\n" + "="*60)
    print("Creating Test Graph Dataset")
    print("="*60)
    test_dataset = CICIDS2017GraphDataset(
        root=str(save_dir / 'test'),
        processed_data=processed_data,
        graph_builder=graph_builder,
        mode='test'
    )

    print("\n" + "="*60)
    print("Graph Dataset Statistics")
    print("="*60)
    print(f"Train dataset: {len(train_dataset)} graphs")
    print(f"Test dataset: {len(test_dataset)} graphs")

    if len(train_dataset) > 0:
        sample = train_dataset[0]
        print(f"\nSample graph:")
        print(f"  Nodes: {sample.num_nodes}")
        print(f"  Edges: {sample.num_edges}")
        print(f"  Node features: {sample.x.shape}")
        print(f"  Edge features: {sample.edge_attr.shape}")
        print(f"  Labels: {sample.y.shape}")

    return train_dataset, test_dataset


if __name__ == '__main__':
    # Example usage
    from preprocess import load_processed_data

    # Load preprocessed data
    processed_data = load_processed_data(
        save_dir='./processed_data',
        task='multiclass'
    )

    # Create graph datasets
    train_dataset, test_dataset = create_graph_datasets(
        processed_data=processed_data,
        save_dir='./graph_data',
        k_neighbors=8
    )

    print("\nGraph datasets created successfully!")
