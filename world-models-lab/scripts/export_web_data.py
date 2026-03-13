#!/usr/bin/env python3
"""
Export latent trajectories to JSON for web visualization.
"""
import argparse
import json
import torch
import numpy as np

from wm.models.vae import VAE
from wm.datasets.synthetic import SyntheticWorldDataset


def export_web_data(args):
    """Export latent trajectories for web demo."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = VAE(latent_dim=args.latent_dim).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("Warning: No checkpoint loaded, using random weights")
    
    model.eval()
    
    # Generate dataset
    dataset = SyntheticWorldDataset(
        num_sequences=args.num_sequences,
        sequence_length=args.sequence_length,
    )
    
    # Export trajectories
    trajectories = []
    
    with torch.no_grad():
        for i in range(min(args.num_sequences, len(dataset))):
            sample = dataset[i]
            frames = sample["frames"].unsqueeze(0).to(device)  # [1, T, C, H, W]
            
            # Encode all frames
            B, T = frames.shape[:2]
            frames_flat = frames.view(B * T, 3, 64, 64)
            mu, logvar = model.encode(frames_flat)
            z = model.reparameterize(mu, logvar)
            z = z.view(T, -1).cpu().numpy()  # [T, latent_dim]
            
            # Simple PCA-like projection to 2D for visualization
            # (in real app, use actual PCA or t-SNE)
            z_2d = z[:, :2]  # Take first 2 dims
            
            # Normalize to [0, 1]
            z_2d = (z_2d - z_2d.min()) / (z_2d.max() - z_2d.min() + 1e-8)
            
            trajectory = {
                "id": i,
                "latents": z_2d.tolist(),
                "length": T,
            }
            trajectories.append(trajectory)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1} sequences")
    
    # Save JSON
    output = {
        "metadata": {
            "latent_dim": args.latent_dim,
            "sequence_length": args.sequence_length,
            "num_sequences": len(trajectories),
        },
        "trajectories": trajectories,
    }
    
    output_path = args.output or "web/data/trajectories.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"Exported {len(trajectories)} trajectories to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--num_sequences", type=int, default=16)
    parser.add_argument("--sequence_length", type=int, default=64)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    
    export_web_data(args)
