import torch
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import time


def train_epoch(model, train_loader, optimizer, device, model_type='vae', beta=1.0):
    """
    Train model for one epoch

    Args:
        model: VAE or GM-VAE model
        train_loader: DataLoader for training data
        optimizer: optimizer
        device: device to train on
        model_type: 'vae' or 'gmvae'
        beta: weight for KL divergence

    Returns:
        avg_loss: average total loss
        avg_recon_loss: average reconstruction loss
        avg_kl_loss: average KL divergence loss
    """
    model.train()
    total_loss = 0
    total_recon_loss = 0
    total_kl_loss = 0
    num_batches = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Forward pass
        if model_type == 'vae':
            recon_batch, mu, logvar = model(batch)
            loss, recon_loss, kl_loss = model.loss_function(
                recon_batch, batch, mu, logvar, beta=beta
            )
        elif model_type == 'gmvae':
            recon_batch, mu, logvar, component_logits = model(batch)
            loss, recon_loss, kl_loss = model.loss_function(
                recon_batch, batch, mu, logvar, component_logits, beta=beta
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # Backward pass
        loss.backward()
        optimizer.step()

        # Accumulate losses
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_kl_loss += kl_loss.item()
        num_batches += 1

    # Calculate averages
    avg_loss = total_loss / len(train_loader.dataset)
    avg_recon_loss = total_recon_loss / len(train_loader.dataset)
    avg_kl_loss = total_kl_loss / len(train_loader.dataset)

    return avg_loss, avg_recon_loss, avg_kl_loss


def evaluate(model, test_loader, device, model_type='vae', beta=1.0):
    """
    Evaluate model on test data

    Args:
        model: VAE or GM-VAE model
        test_loader: DataLoader for test data
        device: device to evaluate on
        model_type: 'vae' or 'gmvae'
        beta: weight for KL divergence

    Returns:
        avg_loss: average total loss
        avg_recon_loss: average reconstruction loss
        avg_kl_loss: average KL divergence loss
    """
    model.eval()
    total_loss = 0
    total_recon_loss = 0
    total_kl_loss = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)

            # Forward pass
            if model_type == 'vae':
                recon_batch, mu, logvar = model(batch)
                loss, recon_loss, kl_loss = model.loss_function(
                    recon_batch, batch, mu, logvar, beta=beta
                )
            elif model_type == 'gmvae':
                recon_batch, mu, logvar, component_logits = model(batch)
                loss, recon_loss, kl_loss = model.loss_function(
                    recon_batch, batch, mu, logvar, component_logits, beta=beta
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            # Accumulate losses
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_kl_loss += kl_loss.item()

    # Calculate averages
    avg_loss = total_loss / len(test_loader.dataset)
    avg_recon_loss = total_recon_loss / len(test_loader.dataset)
    avg_kl_loss = total_kl_loss / len(test_loader.dataset)

    return avg_loss, avg_recon_loss, avg_kl_loss


def train_model(model, train_loader, test_loader, device, model_type='vae',
                num_epochs=50, learning_rate=1e-3, beta=1.0, verbose=True):
    """
    Train model for multiple epochs

    Args:
        model: VAE or GM-VAE model
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
        device: device to train on
        model_type: 'vae' or 'gmvae'
        num_epochs: number of epochs to train
        learning_rate: learning rate for optimizer
        beta: weight for KL divergence
        verbose: whether to print progress

    Returns:
        history: dictionary containing training history
    """
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        'train_loss': [],
        'train_recon_loss': [],
        'train_kl_loss': [],
        'test_loss': [],
        'test_recon_loss': [],
        'test_kl_loss': [],
        'epoch_time': []
    }

    if verbose:
        print(f"\nTraining {model_type.upper()} model...")
        print(f"Device: {device}")
        print(f"Epochs: {num_epochs}, Learning rate: {learning_rate}, Beta: {beta}")
        print("-" * 80)

    for epoch in range(1, num_epochs + 1):
        start_time = time.time()

        # Train
        train_loss, train_recon, train_kl = train_epoch(
            model, train_loader, optimizer, device, model_type, beta
        )

        # Evaluate
        test_loss, test_recon, test_kl = evaluate(
            model, test_loader, device, model_type, beta
        )

        epoch_time = time.time() - start_time

        # Store history
        history['train_loss'].append(train_loss)
        history['train_recon_loss'].append(train_recon)
        history['train_kl_loss'].append(train_kl)
        history['test_loss'].append(test_loss)
        history['test_recon_loss'].append(test_recon)
        history['test_kl_loss'].append(test_kl)
        history['epoch_time'].append(epoch_time)

        # Print progress
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == num_epochs):
            print(f"Epoch {epoch:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} (Recon: {train_recon:.4f}, KL: {train_kl:.4f}) | "
                  f"Test Loss: {test_loss:.4f} (Recon: {test_recon:.4f}, KL: {test_kl:.4f}) | "
                  f"Time: {epoch_time:.2f}s")

    if verbose:
        print("-" * 80)
        print("Training completed!")

    return history
