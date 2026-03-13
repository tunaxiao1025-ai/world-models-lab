"""
Synthetic 2D world dataset for world model learning.
Generates moving shapes that leave trails - like a simple physics simulation.
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class SyntheticWorldDataset(Dataset):
    """
    Generate synthetic 2D world with moving objects.
    
    Each sample is a sequence of frames showing:
    - A ball bouncing in 2D
    - The trajectory is smooth and deterministic with some noise
    """
    
    def __init__(
        self,
        num_sequences: int = 1000,
        sequence_length: int = 64,
        image_size: int = 64,
        num_objects: int = 3,
    ):
        self.num_sequences = num_sequences
        self.sequence_length = sequence_length
        self.image_size = image_size
        self.num_objects = num_objects
        
        # Pre-generate all sequences
        self.sequences = self._generate_sequences()
        
    def _generate_sequences(self) -> list[dict]:
        """Generate all sequences at once."""
        sequences = []
        
        for _ in range(self.num_sequences):
            # Random initial states for objects
            objects = []
            for _ in range(self.num_objects):
                obj = {
                    "pos": np.random.rand(2) * self.image_size,
                    "vel": (np.random.rand(2) - 0.5) * 4,
                    "radius": np.random.randint(4, 10),
                    "color": np.random.rand(3),
                }
                objects.append(obj)
            
            # Generate trajectory
            frames = []
            for _ in range(self.sequence_length):
                frame = self._render_frame(objects)
                frames.append(frame)
                
                # Update physics
                for obj in objects:
                    obj["pos"] += obj["vel"]
                    
                    # Bounce off walls
                    for d in range(2):
                        if obj["pos"][d] < 0 or obj["pos"][d] > self.image_size:
                            obj["vel"][d] *= -1
                            obj["pos"][d] = np.clip(obj["pos"][d], 0, self.image_size)
            
            # Stack frames: [T, H, W, C] -> [T, C, H, W]
            frames = np.stack(frames, axis=0)
            frames = torch.from_numpy(frames).float() / 255.0
            frames = frames.permute(0, 3, 1, 2)  # to [T, C, H, W]
            
            # Random actions (velocity perturbations)
            actions = torch.randn(self.sequence_length, 3)
            
            sequences.append({
                "frames": frames,      # [T, 3, 64, 64]
                "actions": actions,     # [T, 3]
            })
        
        return sequences
    
    def _render_frame(self, objects: list) -> np.ndarray:
        """Render a single frame."""
        frame = np.ones((self.image_size, self.image_size, 3)) * 0.1  # dark background
        
        for obj in objects:
            x, y = int(obj["pos"][0]), int(obj["pos"][1])
            r = obj["radius"]
            
            # Draw circle
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy <= r * r:
                        px, py = x + dx, y + dy
                        if 0 <= px < self.image_size and 0 <= py < self.image_size:
                            frame[py, px] = obj["color"]
        
        return (frame * 255).astype(np.uint8)
    
    def __len__(self) -> int:
        return self.num_sequences
    
    def __getitem__(self, idx: int) -> dict:
        return self.sequences[idx]


def create_dataloaders(
    batch_size: int = 32,
    num_train: int = 800,
    num_val: int = 200,
    sequence_length: int = 64,
    image_size: int = 64,
) -> tuple[DataLoader, DataLoader]:
    """Create train/val dataloaders."""
    
    train_dataset = SyntheticWorldDataset(
        num_sequences=num_train,
        sequence_length=sequence_length,
        image_size=image_size,
    )
    
    val_dataset = SyntheticWorldDataset(
        num_sequences=num_val,
        sequence_length=sequence_length,
        image_size=image_size,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Quick test
    dataset = SyntheticWorldDataset(num_sequences=10, sequence_length=32)
    print(f"Dataset size: {len(dataset)}")
    
    sample = dataset[0]
    print(f"Frames shape: {sample['frames'].shape}")
    print(f"Actions shape: {sample['actions'].shape}")
    
    print("Synthetic dataset test passed!")
