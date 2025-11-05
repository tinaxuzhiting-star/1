import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GMVAE(nn.Module):
    """
    Gaussian Mixture Variational Autoencoder (GM-VAE)
    Uses a Gaussian Mixture Model as the prior distribution
    """
    def __init__(self, input_dim, hidden_dim=128, latent_dim=10, n_components=10):
        super(GMVAE, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.n_components = n_components

        # Encoder layers
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Latent space parameters
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Mixture component inference network
        self.fc_component = nn.Linear(hidden_dim, n_components)

        # Decoder layers
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

        # Gaussian Mixture Model prior parameters (learnable)
        self.prior_mu = nn.Parameter(torch.randn(n_components, latent_dim))
        self.prior_logvar = nn.Parameter(torch.randn(n_components, latent_dim))
        self.prior_weights = nn.Parameter(torch.ones(n_components) / n_components)

    def encode(self, x):
        """
        Encode input to latent distribution parameters and mixture component
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        component_logits = self.fc_component(h)
        return mu, logvar, component_logits

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: z = mu + std * epsilon
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """
        Decode latent vector to reconstruction
        """
        return self.decoder(z)

    def forward(self, x):
        """
        Forward pass through GM-VAE
        """
        mu, logvar, component_logits = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar, component_logits

    def gaussian_log_prob(self, x, mu, logvar):
        """
        Compute log probability of x under Gaussian distribution N(mu, var)
        """
        return -0.5 * (np.log(2 * np.pi) + logvar + (x - mu).pow(2) / logvar.exp())

    def mixture_prior_log_prob(self, z):
        """
        Compute log probability of z under the Gaussian Mixture prior
        """
        # Normalize prior weights to get mixture probabilities
        prior_probs = F.softmax(self.prior_weights, dim=0)

        # Compute log probability for each component
        log_probs = []
        for k in range(self.n_components):
            mu_k = self.prior_mu[k].unsqueeze(0)  # (1, latent_dim)
            logvar_k = self.prior_logvar[k].unsqueeze(0)  # (1, latent_dim)
            log_prob_k = self.gaussian_log_prob(z, mu_k, logvar_k).sum(dim=1)  # (batch_size,)
            log_probs.append(log_prob_k + torch.log(prior_probs[k]))

        # Stack and compute log-sum-exp for mixture
        log_probs = torch.stack(log_probs, dim=1)  # (batch_size, n_components)
        return torch.logsumexp(log_probs, dim=1)  # (batch_size,)

    def loss_function(self, recon_x, x, mu, logvar, component_logits, beta=1.0):
        """
        GM-VAE loss = Reconstruction loss + KL divergence with Gaussian Mixture prior

        Args:
            recon_x: reconstructed input
            x: original input
            mu: mean of latent distribution
            logvar: log variance of latent distribution
            component_logits: logits for mixture component assignment
            beta: weight for KL divergence term
        """
        batch_size = x.size(0)

        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')

        # Sample z for KL computation
        z = self.reparameterize(mu, logvar)

        # Log probability under posterior q(z|x)
        log_q_z = self.gaussian_log_prob(z, mu, logvar).sum(dim=1)  # (batch_size,)

        # Log probability under mixture prior p(z)
        log_p_z = self.mixture_prior_log_prob(z)  # (batch_size,)

        # KL divergence: E_q[log q(z|x) - log p(z)]
        kl_loss = (log_q_z - log_p_z).sum()

        # Component classification loss (encourage discrete component selection)
        component_probs = F.softmax(component_logits, dim=1)
        component_entropy = -(component_probs * torch.log(component_probs + 1e-10)).sum()

        total_loss = recon_loss + beta * kl_loss

        return total_loss, recon_loss, kl_loss

    def sample(self, num_samples, device='cpu'):
        """
        Generate samples from the learned Gaussian Mixture distribution
        """
        with torch.no_grad():
            # Sample mixture components
            prior_probs = F.softmax(self.prior_weights, dim=0).cpu().numpy()
            components = np.random.choice(self.n_components, size=num_samples, p=prior_probs)

            # Sample from selected components
            samples = []
            for i in range(num_samples):
                k = components[i]
                mu_k = self.prior_mu[k]
                std_k = torch.exp(0.5 * self.prior_logvar[k])
                z = mu_k + std_k * torch.randn_like(mu_k)
                samples.append(z)

            z_samples = torch.stack(samples).to(device)
            x_samples = self.decode(z_samples)

        return x_samples

    def get_component_assignment(self, x):
        """
        Get the most likely mixture component for input x
        """
        with torch.no_grad():
            _, _, component_logits = self.encode(x)
            return torch.argmax(component_logits, dim=1)
