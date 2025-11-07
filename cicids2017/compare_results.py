"""
Compare results from different model variants
"""
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_results(model_type):
    """Load results for a specific model type"""
    results_path = Path('./results') / f'{model_type}_results.json'

    if not results_path.exists():
        return None

    with open(results_path, 'r') as f:
        return json.load(f)


def compare_models():
    """Compare all model variants"""
    model_types = ['baseline', 'gating', 'lora', 'both']

    # Collect results
    results_data = []
    for model_type in model_types:
        results = load_results(model_type)
        if results is None:
            print(f"Warning: No results found for {model_type}")
            continue

        test_metrics = results['test_metrics']
        train_results = results['train_results']

        results_data.append({
            'Model': model_type.upper(),
            'Test Accuracy': test_metrics['accuracy'],
            'Test F1': test_metrics['f1'],
            'Test Precision': test_metrics['precision'],
            'Test Recall': test_metrics['recall'],
            'Best Val Acc': train_results['best_acc'],
            'Best Val F1': train_results['best_f1']
        })

    if not results_data:
        print("No results found. Please run experiments first.")
        return

    # Create comparison table
    df = pd.DataFrame(results_data)

    print("\n" + "="*80)
    print("Model Comparison Results")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)

    # Highlight best results
    print("\nBest Results:")
    print(f"  Highest Test Accuracy: {df.loc[df['Test Accuracy'].idxmax(), 'Model']} "
          f"({df['Test Accuracy'].max():.4f})")
    print(f"  Highest Test F1:       {df.loc[df['Test F1'].idxmax(), 'Model']} "
          f"({df['Test F1'].max():.4f})")

    # Calculate improvements over baseline
    if 'BASELINE' in df['Model'].values:
        baseline_acc = df[df['Model'] == 'BASELINE']['Test Accuracy'].values[0]
        baseline_f1 = df[df['Model'] == 'BASELINE']['Test F1'].values[0]

        print("\nImprovements over Baseline:")
        for _, row in df.iterrows():
            if row['Model'] != 'BASELINE':
                acc_gain = (row['Test Accuracy'] - baseline_acc) * 100
                f1_gain = (row['Test F1'] - baseline_f1) * 100
                print(f"  {row['Model']:8s}: Acc +{acc_gain:.2f}%, F1 +{f1_gain:.2f}%")

    # Save comparison table
    df.to_csv('./results/model_comparison.csv', index=False)
    print("\nComparison table saved to: ./results/model_comparison.csv")

    # Plot comparison
    plot_comparison(df)


def plot_comparison(df):
    """Plot comparison charts"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Test Accuracy and F1
    metrics = ['Test Accuracy', 'Test F1']
    df_plot = df.set_index('Model')[metrics]

    df_plot.plot(kind='bar', ax=axes[0], width=0.8)
    axes[0].set_title('Test Performance Comparison', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_ylim([0.8, 1.0])
    axes[0].legend(loc='lower right')
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_xticklabels(df['Model'], rotation=45, ha='right')

    # Plot 2: All metrics radar chart (if available)
    # For simplicity, use grouped bar chart
    metrics_all = ['Test Accuracy', 'Test Precision', 'Test Recall', 'Test F1']
    df_plot_all = df.set_index('Model')[metrics_all]

    df_plot_all.plot(kind='bar', ax=axes[1], width=0.8)
    axes[1].set_title('Detailed Metrics Comparison', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Score', fontsize=12)
    axes[1].set_ylim([0.8, 1.0])
    axes[1].legend(loc='lower right', fontsize=9)
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_xticklabels(df['Model'], rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig('./results/model_comparison.png', dpi=300, bbox_inches='tight')
    print("Comparison plot saved to: ./results/model_comparison.png")
    plt.close()


def plot_training_curves():
    """Plot training curves for all models"""
    model_types = ['baseline', 'gating', 'lora', 'both']
    colors = ['blue', 'green', 'red', 'purple']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for model_type, color in zip(model_types, colors):
        results = load_results(model_type)
        if results is None:
            continue

        train_results = results['train_results']

        # Plot training curves
        epochs = range(1, len(train_results['train_accs']) + 1)
        axes[0].plot(epochs, train_results['train_accs'],
                    label=f'{model_type.upper()} (Train)', color=color, linestyle='--')
        axes[0].plot(epochs, train_results['val_accs'],
                    label=f'{model_type.upper()} (Val)', color=color)

        axes[1].plot(epochs, train_results['val_f1s'],
                    label=model_type.upper(), color=color)

    axes[0].set_title('Accuracy Curves', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(loc='lower right', fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title('Validation F1 Curves', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('F1 Score')
    axes[1].legend(loc='lower right')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('./results/training_curves.png', dpi=300, bbox_inches='tight')
    print("Training curves saved to: ./results/training_curves.png")
    plt.close()


if __name__ == '__main__':
    print("Comparing model results...")

    # Compare final results
    compare_models()

    # Plot training curves
    try:
        plot_training_curves()
    except Exception as e:
        print(f"Could not plot training curves: {e}")

    print("\nDone!")
