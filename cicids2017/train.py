"""
Training script for GAT-Mamba-GCSSM on CICIDS2017
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from tqdm import tqdm
import time
from pathlib import Path
import json

from configs.config import get_config, print_config
from models import GATMambaGCSSM, BaselineGATMamba
from utils.preprocess import CICIDS2017Preprocessor, load_processed_data
from utils.graph_builder import create_graph_datasets


class Trainer:
    """Trainer for GAT-Mamba-GCSSM"""

    def __init__(self, args, model, train_loader, test_loader, device):
        self.args = args
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device

        # Optimizer
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )

        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )

        # Loss function
        self.criterion = torch.nn.CrossEntropyLoss()

        # Tracking
        self.best_acc = 0.0
        self.best_f1 = 0.0
        self.patience_counter = 0
        self.train_losses = []
        self.train_accs = []
        self.val_accs = []
        self.val_f1s = []

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc='Training')
        for batch_idx, data in enumerate(pbar):
            data = data.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            logits, _ = self.model(data)
            loss = self.criterion(logits, data.y)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            labels = data.y.cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)

            # Update progress bar
            if batch_idx % self.args.log_interval == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{accuracy_score(labels, preds):.4f}'
                })

        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        acc = accuracy_score(all_labels, all_preds)

        return avg_loss, acc

    @torch.no_grad()
    def evaluate(self, loader, desc='Validation'):
        """Evaluate on validation/test set"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_logits = []

        for data in tqdm(loader, desc=desc):
            data = data.to(self.device)

            # Forward pass
            logits, _ = self.model(data)
            loss = self.criterion(logits, data.y)

            # Track predictions
            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(data.y.cpu().numpy())
            all_logits.append(logits.cpu())

        # Compute metrics
        avg_loss = total_loss / len(loader)
        acc = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)

        metrics = {
            'loss': avg_loss,
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }

        return metrics

    def train(self):
        """Full training loop"""
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)

        for epoch in range(1, self.args.num_epochs + 1):
            start_time = time.time()

            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)

            # Evaluate
            val_metrics = self.evaluate(self.test_loader, desc='Validation')
            val_acc = val_metrics['accuracy']
            val_f1 = val_metrics['f1']
            self.val_accs.append(val_acc)
            self.val_f1s.append(val_f1)

            # Learning rate scheduling
            self.scheduler.step(val_acc)

            epoch_time = time.time() - start_time

            # Print epoch summary
            print(f"\nEpoch {epoch}/{self.args.num_epochs} ({epoch_time:.2f}s)")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"  Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
            print(f"  Val Precision: {val_metrics['precision']:.4f} | "
                  f"Val Recall: {val_metrics['recall']:.4f}")

            # Save best model
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.best_f1 = val_f1
                self.patience_counter = 0

                if self.args.save_model:
                    self.save_checkpoint(epoch, val_metrics)
                print(f"  ✓ New best accuracy: {self.best_acc:.4f}")
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= self.args.early_stopping:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        print("\n" + "="*60)
        print("Training Complete")
        print("="*60)
        print(f"Best Validation Accuracy: {self.best_acc:.4f}")
        print(f"Best Validation F1: {self.best_f1:.4f}")

        return {
            'best_acc': self.best_acc,
            'best_f1': self.best_f1,
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'val_f1s': self.val_f1s
        }

    def save_checkpoint(self, epoch, metrics):
        """Save model checkpoint"""
        save_dir = Path('./saved_models') / self.args.gcssm_type
        save_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_acc': self.best_acc,
            'best_f1': self.best_f1,
            'metrics': metrics,
            'args': vars(self.args)
        }

        save_path = save_dir / 'best_model.pt'
        torch.save(checkpoint, save_path)
        print(f"  Model saved to {save_path}")

    def final_test(self):
        """Final test evaluation with detailed metrics"""
        print("\n" + "="*60)
        print("Final Test Evaluation")
        print("="*60)

        metrics = self.evaluate(self.test_loader, desc='Testing')

        print(f"\nTest Results:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")

        print(f"\nConfusion Matrix:")
        print(metrics['confusion_matrix'])

        return metrics


def main():
    # Parse arguments
    parser = get_config()
    args = parser.parse_args()

    # Print configuration
    print_config(args)

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Step 1: Data preprocessing (if needed)
    processed_data_path = Path(args.save_dir) / f'processed_data_{args.task}.pkl'

    if not processed_data_path.exists():
        print("\nPreprocessed data not found. Running preprocessing...")
        preprocessor = CICIDS2017Preprocessor(
            data_dir=args.data_dir,
            save_dir=args.save_dir
        )
        processed_data = preprocessor.preprocess_full_pipeline(
            task=args.task,
            test_size=0.2
        )
    else:
        print(f"\nLoading preprocessed data from {processed_data_path}")
        processed_data = load_processed_data(args.save_dir, args.task)

    # Step 2: Graph construction (if needed)
    graph_train_path = Path(args.save_dir) / 'train' / 'processed' / 'graph_data_train.pt'

    if not graph_train_path.exists():
        print("\nGraph datasets not found. Building graphs...")
        train_dataset, test_dataset = create_graph_datasets(
            processed_data=processed_data,
            save_dir=args.save_dir,
            k_neighbors=args.k_neighbors,
            time_window=args.time_window
        )
    else:
        print("\nLoading graph datasets...")
        from utils.graph_builder import CICIDS2017GraphDataset, NetworkTrafficGraphBuilder

        graph_builder = NetworkTrafficGraphBuilder(
            k_neighbors=args.k_neighbors,
            time_window=args.time_window
        )

        train_dataset = CICIDS2017GraphDataset(
            root=str(Path(args.save_dir) / 'train'),
            processed_data=processed_data,
            graph_builder=graph_builder,
            mode='train'
        )

        test_dataset = CICIDS2017GraphDataset(
            root=str(Path(args.save_dir) / 'test'),
            processed_data=processed_data,
            graph_builder=graph_builder,
            mode='test'
        )

    print(f"\nDataset Statistics:")
    print(f"  Train graphs: {len(train_dataset)}")
    print(f"  Test graphs: {len(test_dataset)}")

    # Step 3: Create data loaders
    # Since we have one large graph per split, use batch_size=1
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Step 4: Create model
    print(f"\nBuilding {args.gcssm_type} model...")

    if args.gcssm_type in ['gating', 'lora', 'both']:
        model = GATMambaGCSSM(
            num_features=processed_data['num_features'],
            num_classes=processed_data['num_classes'],
            hidden_dim=args.hidden_dim,
            edge_dim=args.edge_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            gcssm_type=args.gcssm_type,
            mamba_d_state=args.mamba_d_state,
            mamba_d_conv=args.mamba_d_conv,
            lora_rank=args.lora_rank,
            use_time_encoding=args.use_time_encoding
        )
    elif args.gcssm_type == 'baseline':
        model = BaselineGATMamba(
            num_features=processed_data['num_features'],
            num_classes=processed_data['num_classes'],
            hidden_dim=args.hidden_dim,
            edge_dim=args.edge_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout
        )
    else:
        raise ValueError(f"Unknown model type: {args.gcssm_type}")

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Step 5: Train
    trainer = Trainer(args, model, train_loader, test_loader, device)
    train_results = trainer.train()

    # Step 6: Final test
    test_metrics = trainer.final_test()

    # Save results
    results = {
        'train_results': train_results,
        'test_metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in test_metrics.items()},
        'config': vars(args)
    }

    results_path = Path('./results') / f'{args.gcssm_type}_results.json'
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
