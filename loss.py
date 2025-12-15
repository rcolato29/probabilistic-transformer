import numpy as np
import matplotlib.pyplot as plt
import os

def display_loss(results_dir="results_fixed"):
    loss_path = os.path.join(results_dir, "loss_history.npy")
    if not os.path.exists(loss_path):
        print(f"No loss history found at {loss_path}")
        return

    loss_history = np.load(loss_path)
    
    plt.figure(figsize=(10, 6))
    
    if loss_history.ndim == 2 and loss_history.shape[1] == 3:
        plt.plot(loss_history[:, 0], label="Total Loss", linewidth=2)
        plt.plot(loss_history[:, 1], label="NLL Loss", alpha=0.7)
        plt.plot(loss_history[:, 2], label="Physics Loss", alpha=0.7)
    else:
        plt.plot(loss_history, label="Training Loss")
        
    plt.yscale('symlog') # Handle negative values (NLL)
    plt.xlabel("Steps")
    plt.ylabel("Loss (SymLog Scale)")
    plt.title(f"Training Loss History ({results_dir})")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default="results_fixed", help="Directory containing loss_history.npy")
    args = parser.parse_args()
    
    display_loss(args.dir)
