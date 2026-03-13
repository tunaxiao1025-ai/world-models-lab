#!/usr/bin/env python3
"""
Train VAE on synthetic data.
"""
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm

from wm.models.vae import VAE, vae_loss
from wm.datasets.synthetic import create_dataloaders


def train_vae(args):
    """Train VAE."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        batch_size=args.batch_size,
        num_train=800,
        num_val=200,
        sequence_length=args.sequence_length,
    )
    
    # Model
    model = VAE(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            # Flatten sequence: [B, T, C, H, W] -> [B*T, C, H, W]
            frames = batch["frames"]
            B, T = frames.shape[:2]
            frames = frames.view(B * T, 3, 64, 64).to(device)
            
            # Forward
            recon, mu, logvar = model(frames)
            loss = vae_loss(recon, frames, mu, logvar)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item() / len(frames):.4f}"})
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                frames = batch["frames"]
                B, T = frames.shape[:2]
                frames = frames.view(B * T, 3, 64, 64).to(device)
                
                recon, mu, logvar = model(frames)
                loss = vae_loss(recon, frames, mu, logvar)
                val_loss += loss.item()
        
        print(f"Epoch {epoch+1}: Train Loss = {train_loss / len(train_loader.dataset):.4f}, "
              f"Val Loss = {val_loss / len(val_loader.dataset):.4f}")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"vae_epoch{epoch+1}.pt")
            print(f"Saved checkpoint: vae_epoch{epoch+1}.pt")
    
    # Final save
    torch.save(model.state_dict(), "vae_final.pt")
    print("Training complete! Saved vae_final.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--sequence_length", type=int, default=64)
    args = parser.parse_args()
    
    train_vae(args)
