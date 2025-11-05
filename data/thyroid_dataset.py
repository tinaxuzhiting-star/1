import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import urllib.request
import pandas as pd


class ThyroidDataset(Dataset):
    """
    Thyroid Disease Dataset from UCI Machine Learning Repository
    """
    def __init__(self, data, transform=None):
        self.data = torch.FloatTensor(data)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample


def download_thyroid_data(data_dir='./data/raw'):
    """
    Download Thyroid dataset from UCI repository
    """
    os.makedirs(data_dir, exist_ok=True)

    # URL for thyroid dataset (using ann-thyroid dataset)
    urls = {
        'train': 'https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-train.data',
        'test': 'https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-test.data'
    }

    files = {}
    for split, url in urls.items():
        filepath = os.path.join(data_dir, f'thyroid_{split}.data')
        if not os.path.exists(filepath):
            print(f"Downloading {split} data...")
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f"Downloaded to {filepath}")
            except Exception as e:
                print(f"Error downloading {split} data: {e}")
                print("Will generate synthetic data instead...")
                return None, None
        files[split] = filepath

    return files['train'], files['test']


def load_thyroid_data(data_dir='./data/raw', test_size=0.2, random_state=42):
    """
    Load and preprocess Thyroid dataset

    Returns:
        train_data: training data (numpy array)
        test_data: test data (numpy array)
        input_dim: dimension of input features
    """
    print("Loading Thyroid dataset...")

    # Try to download data
    train_file, test_file = download_thyroid_data(data_dir)

    if train_file is None or not os.path.exists(train_file):
        print("Using synthetic Thyroid-like data for demonstration...")
        return generate_synthetic_thyroid_data(test_size=test_size, random_state=random_state)

    # Load data from files
    try:
        train_data = np.loadtxt(train_file)
        test_data = np.loadtxt(test_file)

        # The last column is usually the label, we'll use features only
        X_train = train_data[:, :-1]
        X_test = test_data[:, :-1]

        # Normalize the data
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        input_dim = X_train.shape[1]

        print(f"Train data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        print(f"Input dimension: {input_dim}")

        return X_train, X_test, input_dim

    except Exception as e:
        print(f"Error loading data files: {e}")
        print("Using synthetic Thyroid-like data for demonstration...")
        return generate_synthetic_thyroid_data(test_size=test_size, random_state=random_state)


def generate_synthetic_thyroid_data(n_samples=3772, n_features=21, test_size=0.2, random_state=42):
    """
    Generate synthetic data similar to Thyroid dataset for demonstration

    The real Thyroid dataset has 21 features and about 3772 training samples
    """
    np.random.seed(random_state)

    print(f"Generating synthetic Thyroid-like data with {n_samples} samples and {n_features} features...")

    # Generate synthetic data with multiple clusters (simulating thyroid conditions)
    n_clusters = 3
    samples_per_cluster = n_samples // n_clusters

    data = []
    for i in range(n_clusters):
        # Create cluster with different means
        mean = np.random.randn(n_features) * 2
        cov = np.eye(n_features) * (0.5 + np.random.rand())
        cluster_data = np.random.multivariate_normal(mean, cov, samples_per_cluster)
        data.append(cluster_data)

    # Add some noise samples
    remaining = n_samples - (samples_per_cluster * n_clusters)
    if remaining > 0:
        noise_data = np.random.randn(remaining, n_features) * 3
        data.append(noise_data)

    data = np.vstack(data)

    # Shuffle the data
    indices = np.random.permutation(len(data))
    data = data[indices]

    # Normalize
    scaler = StandardScaler()
    data = scaler.fit_transform(data)

    # Split into train and test
    X_train, X_test = train_test_split(data, test_size=test_size, random_state=random_state)

    input_dim = n_features

    print(f"Train data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Input dimension: {input_dim}")

    return X_train, X_test, input_dim


def get_data_loaders(batch_size=128, test_size=0.2, random_state=42, data_dir='./data/raw'):
    """
    Create DataLoaders for training and testing

    Args:
        batch_size: batch size for training
        test_size: proportion of data for testing
        random_state: random seed
        data_dir: directory to store/load data

    Returns:
        train_loader: DataLoader for training
        test_loader: DataLoader for testing
        input_dim: dimension of input features
    """
    # Load data
    X_train, X_test, input_dim = load_thyroid_data(
        data_dir=data_dir,
        test_size=test_size,
        random_state=random_state
    )

    # Create datasets
    train_dataset = ThyroidDataset(X_train)
    test_dataset = ThyroidDataset(X_test)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader, input_dim
