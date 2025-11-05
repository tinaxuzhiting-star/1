"""
Main script to compare VAE and GM-VAE models on Thyroid dataset
"""

import os
import argparse
import torch
import numpy as np
import random
import json

from models import VAE, GMVAE
from data import get_data_loaders
from utils import (
    train_model,
    compute_reconstruction_metrics,
    compute_latent_statistics,
    plot_training_history,
    compare_models,
    print_comparison_summary
)


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main(args):
    # Set random seed
    set_seed(args.seed)

    # Create results directory
    os.makedirs(args.results_dir, exist_ok=True)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print(f"\n{'='*80}")
    print(f"VAE vs GM-VAE Comparison on Thyroid Dataset")
    print(f"{'='*80}")
    print(f"Device: {device}")
    print(f"Random seed: {args.seed}")
    print(f"{'='*80}\n")

    # Load data
    print("Loading Thyroid dataset...")
    train_loader, test_loader, input_dim = get_data_loaders(
        batch_size=args.batch_size,
        test_size=args.test_size,
        random_state=args.seed,
        data_dir='./data/raw'
    )
    print(f"Input dimension: {input_dim}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # ========== Train VAE ==========
    print("\n" + "="*80)
    print("Training VAE Model")
    print("="*80)

    vae_model = VAE(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim
    ).to(device)

    print(f"VAE Architecture:")
    print(f"  Input dim: {input_dim}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Latent dim: {args.latent_dim}")
    print(f"  Total parameters: {sum(p.numel() for p in vae_model.parameters()):,}")

    vae_history = train_model(
        model=vae_model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        model_type='vae',
        num_epochs=args.epochs,
        learning_rate=args.lr,
        beta=args.beta,
        verbose=True
    )

    # ========== Train GM-VAE ==========
    print("\n" + "="*80)
    print("Training GM-VAE Model")
    print("="*80)

    gmvae_model = GMVAE(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        n_components=args.n_components
    ).to(device)

    print(f"GM-VAE Architecture:")
    print(f"  Input dim: {input_dim}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Latent dim: {args.latent_dim}")
    print(f"  Number of components: {args.n_components}")
    print(f"  Total parameters: {sum(p.numel() for p in gmvae_model.parameters()):,}")

    gmvae_history = train_model(
        model=gmvae_model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        model_type='gmvae',
        num_epochs=args.epochs,
        learning_rate=args.lr,
        beta=args.beta,
        verbose=True
    )

    # ========== Compute additional metrics ==========
    print("\n" + "="*80)
    print("Computing Additional Metrics")
    print("="*80)

    # VAE metrics
    print("\nEvaluating VAE...")
    vae_mse, vae_mae = compute_reconstruction_metrics(
        vae_model, test_loader, device, model_type='vae'
    )
    vae_latent_mean, vae_latent_std = compute_latent_statistics(
        vae_model, test_loader, device, model_type='vae'
    )

    print(f"VAE Test MSE: {vae_mse:.6f}")
    print(f"VAE Test MAE: {vae_mae:.6f}")
    print(f"VAE Latent space mean: {np.mean(vae_latent_mean):.6f}")
    print(f"VAE Latent space std: {np.mean(vae_latent_std):.6f}")

    # GM-VAE metrics
    print("\nEvaluating GM-VAE...")
    gmvae_mse, gmvae_mae = compute_reconstruction_metrics(
        gmvae_model, test_loader, device, model_type='gmvae'
    )
    gmvae_latent_mean, gmvae_latent_std = compute_latent_statistics(
        gmvae_model, test_loader, device, model_type='gmvae'
    )

    print(f"GM-VAE Test MSE: {gmvae_mse:.6f}")
    print(f"GM-VAE Test MAE: {gmvae_mae:.6f}")
    print(f"GM-VAE Latent space mean: {np.mean(gmvae_latent_mean):.6f}")
    print(f"GM-VAE Latent space std: {np.mean(gmvae_latent_std):.6f}")

    # ========== Save results ==========
    print("\n" + "="*80)
    print("Saving Results")
    print("="*80)

    # Prepare metrics dictionaries
    vae_metrics = {
        'test_loss': vae_history['test_loss'][-1],
        'test_recon_loss': vae_history['test_recon_loss'][-1],
        'test_kl_loss': vae_history['test_kl_loss'][-1],
        'test_mse': vae_mse,
        'test_mae': vae_mae,
        'latent_mean': float(np.mean(vae_latent_mean)),
        'latent_std': float(np.mean(vae_latent_std))
    }

    gmvae_metrics = {
        'test_loss': gmvae_history['test_loss'][-1],
        'test_recon_loss': gmvae_history['test_recon_loss'][-1],
        'test_kl_loss': gmvae_history['test_kl_loss'][-1],
        'test_mse': gmvae_mse,
        'test_mae': gmvae_mae,
        'latent_mean': float(np.mean(gmvae_latent_mean)),
        'latent_std': float(np.mean(gmvae_latent_std))
    }

    # Save metrics to JSON
    results = {
        'vae': vae_metrics,
        'gmvae': gmvae_metrics,
        'config': vars(args)
    }

    results_file = os.path.join(args.results_dir, 'comparison_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {results_file}")

    # Save models
    vae_model_path = os.path.join(args.results_dir, 'vae_model.pth')
    torch.save(vae_model.state_dict(), vae_model_path)
    print(f"VAE model saved to {vae_model_path}")

    gmvae_model_path = os.path.join(args.results_dir, 'gmvae_model.pth')
    torch.save(gmvae_model.state_dict(), gmvae_model_path)
    print(f"GM-VAE model saved to {gmvae_model_path}")

    # Plot individual training histories
    vae_plot_path = os.path.join(args.results_dir, 'vae_training_history.png')
    plot_training_history(vae_history, 'VAE', save_path=vae_plot_path)

    gmvae_plot_path = os.path.join(args.results_dir, 'gmvae_training_history.png')
    plot_training_history(gmvae_history, 'GM-VAE', save_path=gmvae_plot_path)

    # Plot comparison
    comparison_plot_path = os.path.join(args.results_dir, 'model_comparison.png')
    compare_models(vae_history, gmvae_history, save_path=comparison_plot_path)

    # ========== Print final comparison ==========
    print_comparison_summary(vae_metrics, gmvae_metrics)

    print("\nExperiment completed successfully!")
    print(f"All results saved to {args.results_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare VAE and GM-VAE on Thyroid dataset')

    # Data parameters
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for training (default: 128)')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Proportion of data for testing (default: 0.2)')

    # Model parameters
    parser.add_argument('--hidden-dim', type=int, default=128,
                        help='Hidden layer dimension (default: 128)')
    parser.add_argument('--latent-dim', type=int, default=10,
                        help='Latent space dimension (default: 10)')
    parser.add_argument('--n-components', type=int, default=10,
                        help='Number of Gaussian components for GM-VAE (default: 10)')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--beta', type=float, default=1.0,
                        help='Weight for KL divergence term (default: 1.0)')

    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disable CUDA training')
    parser.add_argument('--results-dir', type=str, default='./results',
                        help='Directory to save results (default: ./results)')

    args = parser.parse_args()
    main(args)
