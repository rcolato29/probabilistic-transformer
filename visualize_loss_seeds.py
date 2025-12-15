import numpy as np
import matplotlib.pyplot as plt
import torch
from train import train_model
import os
import argparse

def train_and_visualize_seeds(num_seeds=10, steps=2000, mode="fixed"):
    # Use a range of seeds
    seeds = range(42, 42 + num_seeds)
    all_losses = []
    
    print(f"Starting training on {num_seeds} seeds with {steps} steps each...")
    
    for i, seed in enumerate(seeds):
        print(f"\n{'='*40}")
        print(f"Run {i+1}/{num_seeds} (Seed {seed})")
        print(f"{'='*40}")
        
        # Run training
        # Note: This will overwrite checkpoints and result images in the default directories.
        # This is expected behavior as we are using the existing train_model function.
        _, loss_history = train_model(mode=mode, steps=steps, seed=seed, lr=1e-4)
        
        # loss_history is a list of [total, nll, phys]
        all_losses.append(np.array(loss_history))
        
    # Shape: [num_seeds, steps, 3]
    all_losses = np.array(all_losses)
    
    # Calculate stats
    # Mean and Std across seeds (axis 0)
    mean_loss = np.mean(all_losses, axis=0) # [steps, 3]
    std_loss = np.std(all_losses, axis=0)   # [steps, 3]
    
    # Plotting
    steps_range = np.arange(len(mean_loss))
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    titles = ["Total Loss", "NLL Loss", "Physics Loss"]
    
    for i in range(3):
        ax = axes[i]
        mu = mean_loss[:, i]
        sigma = std_loss[:, i]
        
        # Plot individual runs lightly
        for j in range(num_seeds):
            ax.plot(steps_range, all_losses[j, :, i], color='gray', alpha=0.15, linewidth=1)
            
        # Plot Mean
        ax.plot(steps_range, mu, label="Mean Loss", color='blue', linewidth=2)
        
        # Plot Region (Mean +/- Std)
        ax.fill_between(steps_range, mu - sigma, mu + sigma, color='blue', alpha=0.2, label="Std Dev")
        
        ax.set_title(titles[i])
        ax.set_xlabel("Steps")
        ax.set_ylabel("Loss")
        ax.set_yscale('symlog')
        ax.grid(True, which="both", ls="-", alpha=0.2)
        ax.legend()
        
    plt.tight_layout()
    save_path = f"loss_variance_{num_seeds}seeds_{steps}steps.png"
    plt.savefig(save_path)
    print(f"\nSaved loss variance plot to {save_path}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train model on multiple seeds and visualize loss variance.")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds to train (default: 10)")
    parser.add_argument("--steps", type=int, default=2000, help="Number of steps per run (default: 2000)")
    parser.add_argument("--mode", type=str, default="fixed", choices=["fixed", "variable"], help="Training mode")
    args = parser.parse_args()
    
    train_and_visualize_seeds(num_seeds=args.seeds, steps=args.steps, mode=args.mode)
