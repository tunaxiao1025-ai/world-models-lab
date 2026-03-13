"""
Simple VAE for 64x64 RGB images.
Educational implementation with encoder/decoder.
"""
import torch
import torch.nn as nn


class VAE(nn.Module):
    """Variational Autoencoder for image encoding/decoding."""
    
    def __init__(self, latent_dim: int = 32, image_channels: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Encoder: 64x64x3 -> ... -> latent
        self.encoder = nn.Sequential(
            # 64x64
            nn.Conv2d(image_channels, 32, 4, 2, 1),
            nn.ReLU(),
            # 32x32
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            # 16x16
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            # 8x8
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(),
            # 4x4
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.ReLU(),
            # 2x2
            nn.Flatten(),
        )
        
        # Latent space parameters
        self.fc_mu = nn.Linear(512 * 2 * 2, latent_dim)
        self.fc_logvar = nn.Linear(512 * 2 * 2, latent_dim)
        
        # Decoder: latent -> ... -> 64x64x3
        self.decoder_fc = nn.Linear(latent_dim, 512 * 2 * 2)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.ReLU(),
            # 4x4 -> 8x8
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(32, image_channels, 4, 2, 1),
            nn.Sigmoid(),
        )
    
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode image to latent distribution parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for sampling."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to image."""
        h = self.decoder_fc(z)
        h = h.view(-1, 512, 2, 2)
        return self.decoder(h)
    
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass: encode -> sample -> decode."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def vae_loss(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """VAE loss = reconstruction loss + KL divergence."""
    # Reconstruction loss (MSE)
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
    
    # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + kl_loss


if __name__ == "__main__":
    # Quick test
    model = VAE(latent_dim=32)
    x = torch.randn(4, 3, 64, 64)
    recon, mu, logvar = model(x)
    print(f"Input: {x.shape}")
    print(f"Reconstructed: {recon.shape}")
    print(f"Latent mu: {mu.shape}")
    print("VAE test passed!")
