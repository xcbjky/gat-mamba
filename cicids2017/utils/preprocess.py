"""
CICIDS2017 Data Preprocessing Utilities
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os
import pickle
from pathlib import Path

class CICIDS2017Preprocessor:
    """
    Preprocessor for CICIDS2017 dataset
    """
    def __init__(self, data_dir, save_dir='./processed_data'):
        self.data_dir = Path(data_dir)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        # CICIDS2017 attack types mapping
        self.attack_mapping = {
            'BENIGN': 0,
            'FTP-Patator': 1,
            'SSH-Patator': 2,
            'DoS Slowloris': 3,
            'DoS Slowhttptest': 4,
            'DoS Hulk': 5,
            'DoS GoldenEye': 6,
            'Heartbleed': 7,
            'Web Attack � Brute Force': 8,
            'Web Attack � XSS': 9,
            'Web Attack � Sql Injection': 10,
            'Infiltration': 11,
            'Bot': 12,
            'PortScan': 13,
            'DDoS': 14
        }

    def load_csv_files(self):
        """Load all CICIDS2017 CSV files"""
        print("Loading CICIDS2017 CSV files...")
        dfs = []

        csv_files = list(self.data_dir.glob('*.csv'))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")

        for csv_file in csv_files:
            print(f"  Loading {csv_file.name}...")
            try:
                df = pd.read_csv(csv_file, encoding='utf-8', low_memory=False)
                dfs.append(df)
            except Exception as e:
                print(f"  Error loading {csv_file.name}: {e}")
                continue

        if not dfs:
            raise ValueError("No data loaded from CSV files")

        # Combine all dataframes
        df = pd.concat(dfs, ignore_index=True)
        print(f"Total samples loaded: {len(df)}")

        return df

    def clean_data(self, df):
        """Clean and prepare data"""
        print("\nCleaning data...")

        # Normalize column names
        df.columns = df.columns.str.strip()

        # Handle the label column (might be ' Label' or 'Label')
        label_col = [col for col in df.columns if 'label' in col.lower()][0]
        df.rename(columns={label_col: 'Label'}, inplace=True)

        print(f"Original shape: {df.shape}")

        # Remove rows with missing labels
        df = df.dropna(subset=['Label'])

        # Replace infinity values with NaN
        df = df.replace([np.inf, -np.inf], np.nan)

        # Fill NaN values with 0
        df = df.fillna(0)

        # Remove duplicate rows
        df = df.drop_duplicates()

        print(f"After cleaning: {df.shape}")
        print(f"\nLabel distribution:")
        print(df['Label'].value_counts())

        return df

    def extract_features(self, df):
        """Extract and prepare features"""
        print("\nExtracting features...")

        # Identify feature columns (exclude label and metadata)
        exclude_cols = ['Label']

        # Try to identify IP and Port columns for graph construction
        ip_port_cols = []
        for col in df.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in
                   ['source ip', 'destination ip', 'src ip', 'dst ip',
                    'source port', 'destination port', 'src port', 'dst port',
                    'timestamp', 'flow id']):
                ip_port_cols.append(col)

        # Separate metadata and features
        metadata_cols = ip_port_cols + ['Label']
        feature_cols = [col for col in df.columns if col not in metadata_cols]

        print(f"Metadata columns ({len(metadata_cols)}): {metadata_cols[:5]}...")
        print(f"Feature columns ({len(feature_cols)}): {len(feature_cols)}")

        # Extract metadata
        metadata = df[metadata_cols].copy() if metadata_cols else pd.DataFrame()

        # Extract features
        X = df[feature_cols].copy()

        # Convert to numeric (some columns might be strings)
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')

        # Fill any remaining NaN
        X = X.fillna(0)

        # Remove constant columns
        constant_cols = [col for col in X.columns if X[col].nunique() <= 1]
        if constant_cols:
            print(f"Removing {len(constant_cols)} constant columns")
            X = X.drop(columns=constant_cols)

        print(f"Final feature shape: {X.shape}")

        return X, metadata

    def encode_labels(self, df, task='multiclass'):
        """Encode labels for classification task"""
        print(f"\nEncoding labels for {task} task...")

        labels = df['Label'].values

        if task == 'binary':
            # Binary: 0 for BENIGN, 1 for any attack
            y = np.where(labels == 'BENIGN', 0, 1)
            print(f"Binary classes: BENIGN (0), ATTACK (1)")
            print(f"Distribution: {np.bincount(y)}")
        else:
            # Multiclass: use label encoder
            self.label_encoder.fit(labels)
            y = self.label_encoder.transform(labels)
            print(f"Classes ({len(self.label_encoder.classes_)}):")
            for i, label in enumerate(self.label_encoder.classes_):
                count = np.sum(y == i)
                print(f"  {i}: {label:.<40} {count:>8} samples")

        return y

    def normalize_features(self, X_train, X_test=None):
        """Normalize features using StandardScaler"""
        print("\nNormalizing features...")

        X_train_scaled = self.scaler.fit_transform(X_train)

        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled

        return X_train_scaled

    def preprocess_full_pipeline(self, task='multiclass', test_size=0.2, sample_size=None):
        """
        Full preprocessing pipeline

        Args:
            task: 'binary' or 'multiclass'
            test_size: Test set ratio
            sample_size: If specified, randomly sample this many rows (for quick testing)

        Returns:
            Dictionary containing processed data and metadata
        """
        # Load data
        df = self.load_csv_files()

        # Sample if specified
        if sample_size and sample_size < len(df):
            print(f"\nSampling {sample_size} rows for quick testing...")
            df = df.sample(n=sample_size, random_state=42)

        # Clean data
        df = self.clean_data(df)

        # Extract features and metadata
        X, metadata = self.extract_features(df)

        # Encode labels
        y = self.encode_labels(df, task=task)

        # Train-test split
        print(f"\nSplitting data (test_size={test_size})...")
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, np.arange(len(y)), test_size=test_size,
            random_state=42, stratify=y
        )

        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")

        # Normalize features
        X_train_scaled, X_test_scaled = self.normalize_features(X_train, X_test)

        # Prepare metadata for train/test
        if not metadata.empty:
            metadata_train = metadata.iloc[idx_train].reset_index(drop=True)
            metadata_test = metadata.iloc[idx_test].reset_index(drop=True)
        else:
            metadata_train = pd.DataFrame()
            metadata_test = pd.DataFrame()

        # Prepare result dictionary
        result = {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'metadata_train': metadata_train,
            'metadata_test': metadata_test,
            'feature_names': X.columns.tolist(),
            'label_encoder': self.label_encoder if task == 'multiclass' else None,
            'scaler': self.scaler,
            'task': task,
            'num_features': X_train_scaled.shape[1],
            'num_classes': len(np.unique(y))
        }

        # Save processed data
        save_path = self.save_dir / f'processed_data_{task}.pkl'
        print(f"\nSaving processed data to {save_path}...")
        with open(save_path, 'wb') as f:
            pickle.dump(result, f)

        print("Preprocessing complete!")

        return result


def load_processed_data(save_dir='./processed_data', task='multiclass'):
    """Load preprocessed data"""
    save_path = Path(save_dir) / f'processed_data_{task}.pkl'

    if not save_path.exists():
        raise FileNotFoundError(f"Processed data not found at {save_path}")

    print(f"Loading processed data from {save_path}...")
    with open(save_path, 'rb') as f:
        data = pickle.load(f)

    print(f"Loaded data: {data['X_train'].shape[0]} train, "
          f"{data['X_test'].shape[0]} test samples")

    return data


if __name__ == '__main__':
    # Example usage
    preprocessor = CICIDS2017Preprocessor(
        data_dir='./data/cicids2017',
        save_dir='./processed_data'
    )

    # Process data (use sample_size for quick testing)
    data = preprocessor.preprocess_full_pipeline(
        task='multiclass',
        test_size=0.2,
        sample_size=10000  # Remove this for full dataset
    )

    print("\nPreprocessed data keys:", data.keys())
    print(f"Feature dimension: {data['num_features']}")
    print(f"Number of classes: {data['num_classes']}")
