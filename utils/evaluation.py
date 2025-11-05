import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import os


def compute_reconstruction_metrics(model, data_loader, device, model_type='vae'):
    """
    Compute reconstruction metrics (MSE, MAE)

    Args:
        model: trained model
        data_loader: DataLoader
        device: device
        model_type: 'vae' or 'gmvae'

    Returns:
        mse: mean squared error
        mae: mean absolute error
    """
    model.eval()
    all_original = []
    all_reconstructed = []

    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)

            # Get reconstruction
            if model_type == 'vae':
                recon_batch, _, _ = model(batch)
            elif model_type == 'gmvae':
                recon_batch, _, _, _ = model(batch)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            all_original.append(batch.cpu().numpy())
            all_reconstructed.append(recon_batch.cpu().numpy())

    all_original = np.vstack(all_original)
    all_reconstructed = np.vstack(all_reconstructed)

    mse = mean_squared_error(all_original, all_reconstructed)
    mae = mean_absolute_error(all_original, all_reconstructed)

    return mse, mae


def compute_latent_statistics(model, data_loader, device, model_type='vae'):
    """
    Compute statistics of the latent space

    Args:
        model: trained model
        data_loader: DataLoader
        device: device
        model_type: 'vae' or 'gmvae'

    Returns:
        latent_mean: mean of latent representations
        latent_std: standard deviation of latent representations
    """
    model.eval()
    all_mu = []

    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)

            if model_type == 'vae':
                mu, _ = model.encode(batch)
            elif model_type == 'gmvae':
                mu, _, _ = model.encode(batch)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            all_mu.append(mu.cpu().numpy())

    all_mu = np.vstack(all_mu)
    latent_mean = np.mean(all_mu, axis=0)
    latent_std = np.std(all_mu, axis=0)

    return latent_mean, latent_std


def plot_training_history(history, model_name, save_path=None):
    """
    Plot training history

    Args:
        history: training history dictionary
        model_name: name of the model
        save_path: path to save the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Total loss
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['test_loss'], label='Test')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Total Loss')
    axes[0].set_title(f'{model_name} - Total Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Reconstruction loss
    axes[1].plot(history['train_recon_loss'], label='Train')
    axes[1].plot(history['test_recon_loss'], label='Test')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Reconstruction Loss')
    axes[1].set_title(f'{model_name} - Reconstruction Loss')
    axes[1].legend()
    axes[1].grid(True)

    # KL divergence
    axes[2].plot(history['train_kl_loss'], label='Train')
    axes[2].plot(history['test_kl_loss'], label='Test')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('KL Divergence')
    axes[2].set_title(f'{model_name} - KL Divergence')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

    plt.close()


def compare_models(vae_history, gmvae_history, save_path=None):
    """
    Compare VAE and GM-VAE training histories

    Args:
        vae_history: VAE training history
        gmvae_history: GM-VAE training history
        save_path: path to save the comparison plot
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # Training losses
    axes[0, 0].plot(vae_history['train_loss'], label='VAE', alpha=0.7)
    axes[0, 0].plot(gmvae_history['train_loss'], label='GM-VAE', alpha=0.7)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Total Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(vae_history['train_recon_loss'], label='VAE', alpha=0.7)
    axes[0, 1].plot(gmvae_history['train_recon_loss'], label='GM-VAE', alpha=0.7)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Training Reconstruction Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[0, 2].plot(vae_history['train_kl_loss'], label='VAE', alpha=0.7)
    axes[0, 2].plot(gmvae_history['train_kl_loss'], label='GM-VAE', alpha=0.7)
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].set_title('Training KL Divergence')
    axes[0, 2].legend()
    axes[0, 2].grid(True)

    # Test losses
    axes[1, 0].plot(vae_history['test_loss'], label='VAE', alpha=0.7)
    axes[1, 0].plot(gmvae_history['test_loss'], label='GM-VAE', alpha=0.7)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Test Total Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].plot(vae_history['test_recon_loss'], label='VAE', alpha=0.7)
    axes[1, 1].plot(gmvae_history['test_recon_loss'], label='GM-VAE', alpha=0.7)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Test Reconstruction Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    axes[1, 2].plot(vae_history['test_kl_loss'], label='VAE', alpha=0.7)
    axes[1, 2].plot(gmvae_history['test_kl_loss'], label='GM-VAE', alpha=0.7)
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Loss')
    axes[1, 2].set_title('Test KL Divergence')
    axes[1, 2].legend()
    axes[1, 2].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")

    plt.close()


def print_comparison_summary(vae_metrics, gmvae_metrics):
    """
    Print a summary comparing VAE and GM-VAE metrics

    Args:
        vae_metrics: dictionary with VAE metrics
        gmvae_metrics: dictionary with GM-VAE metrics
    """
    print("\n" + "=" * 80)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 80)

    print(f"\n{'Metric':<30} {'VAE':<20} {'GM-VAE':<20} {'Winner':<10}")
    print("-" * 80)

    metrics_to_compare = [
        ('Final Test Loss', 'test_loss', 'lower'),
        ('Final Test Recon Loss', 'test_recon_loss', 'lower'),
        ('Final Test KL Loss', 'test_kl_loss', 'lower'),
        ('Test MSE', 'test_mse', 'lower'),
        ('Test MAE', 'test_mae', 'lower'),
    ]

    vae_wins = 0
    gmvae_wins = 0

    for metric_name, metric_key, comparison in metrics_to_compare:
        if metric_key in vae_metrics and metric_key in gmvae_metrics:
            vae_val = vae_metrics[metric_key]
            gmvae_val = gmvae_metrics[metric_key]

            if comparison == 'lower':
                winner = 'VAE' if vae_val < gmvae_val else 'GM-VAE'
                if vae_val < gmvae_val:
                    vae_wins += 1
                else:
                    gmvae_wins += 1
            else:
                winner = 'VAE' if vae_val > gmvae_val else 'GM-VAE'
                if vae_val > gmvae_val:
                    vae_wins += 1
                else:
                    gmvae_wins += 1

            print(f"{metric_name:<30} {vae_val:<20.6f} {gmvae_val:<20.6f} {winner:<10}")

    print("-" * 80)
    print(f"\nOverall: VAE wins {vae_wins} metrics, GM-VAE wins {gmvae_wins} metrics")
    print("=" * 80 + "\n")
