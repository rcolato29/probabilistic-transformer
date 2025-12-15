import torch
import os
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import matplotlib.pyplot as plt
from physics import PhysicsDataset, visualize_results, batched_calculate_2cxm, visualize_dataset, visualize_defect
from models import ParameterEstimatorTransformer, PhysicsGuidedMDNLoss

def set_seed(seed):
    """Set random seed for reproducibility across all components."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Ensure deterministic behavior for consistent weights
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ==========================================
# 4. Training Engine
# ==========================================

def train_model(mode="fixed", steps=2000, load_path=None, seed=None, lr=1e-5):
    # Set seed if provided to ensure different random initial weights
    if seed is not None:
        set_seed(seed)
        print(f"Random seed set to {seed}")

    # Device selection: MPS -> CUDA -> CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    print(f"Training in [{mode.upper()}] mode on {device}...")
    
    # Config
    fixed = (mode == "fixed")
    variable_time = (mode == "variable")
    
    # Increased batch size for more data throughput
    dataset = PhysicsDataset(batch_size=128, fixed_aif=fixed, variable_time=variable_time)
    
    # Visualize dataset before training
    visualize_dataset(dataset, save_path=f"dataset_sample_{mode}.png")
    
    if load_path and os.path.exists(load_path):
        model = ParameterEstimatorTransformer.load(load_path, device=device)
        print(f"Resuming training from {load_path}")
    else:
        model = ParameterEstimatorTransformer().to(device)
        print("Starting training from scratch")
        
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    # Add Scheduler: Reduce LR by factor of 0.5 if loss doesn't improve for 500 steps
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=500)
    
    # Use the new Physics-Guided MDN Loss
    loss_fn = PhysicsGuidedMDNLoss(lambda_physics=1.0).to(device)
    
    loss_history = []
    
    # Training Loop
    iter_data = iter(dataset)
    
    for step in range(steps):
        # Warm-up: Turn off Physics Loss for first 500 steps
        if step < 500:
            loss_fn.lambda_physics = 0.0
        else:
            loss_fn.lambda_physics = 1.0
            
        myo, aif, time, target_params = next(iter_data)
        
        # Move to GPU
        myo, aif, time, target_params = myo.to(device), aif.to(device), time.to(device), target_params.to(device)
        
        optimizer.zero_grad()
        
        # Forward (Now returns mu, sigma, pi)
        mu, sigma, pi = model(myo, aif, time)
        
        # Calculate Loss
        loss, nll, phys_loss = loss_fn(mu, sigma, pi, target_params, myo, time, aif)
        
        loss.backward()
        optimizer.step()
        
        # Step the scheduler at the end using the total loss
        scheduler.step(loss)
        
        loss_history.append([loss.item(), nll.item(), phys_loss.item()])
        
        if step % 500 == 0:
            print(f"Step {step}: Total Loss = {loss.item():.6f} | NLL = {nll.item():.6f} | Phys = {phys_loss.item():.6f}")
            visualize_results(model, step, save_dir=f"results_{mode}")
            visualize_defect(model, step, save_dir=f"results_{mode}")
            model.save(f"checkpoints/{mode}_model_step_{step}.pth")
            
            # Save loss history
            np.save(f"results_{mode}/loss_history.npy", np.array(loss_history))

    # Save final loss history
    np.save(f"results_{mode}/loss_history.npy", np.array(loss_history))
    
    # Final visualization
    # visualize_results(model, steps, save_dir=f"results_{mode}")
    
    return model, loss_history

# ==========================================
# 5. Run & Visualize
# ==========================================

# if __name__ == "__main__":
#     import os
    
#     # --- LEVEL 1: Fixed AIF (Easy) ---
#     print("--- STARTING LEVEL 1: FIXED AIF ---")
#     # Set load_path to a file path to resume, e.g., "checkpoints/fixed_model_step_1000.pth"
#     model_fixed, losses_fixed = train_model(mode="fixed", steps=3000, load_path=None)
    
#     # --- LEVEL 2: Variable AIF & Time (Hard) ---
#     print("\n--- STARTING LEVEL 2: VARIABLE AIF/TIME ---")
#     # We can continue training the same model or start fresh. 
#     # Here we start fresh to see the difficulty difference.
#     model_var, losses_var = train_model(mode="variable", steps=3000, load_path=None)

# ==========================================
# 5. Run & Visualize
# ==========================================

if __name__ == "__main__":
    
    # --- LEVEL 1: Fixed AIF (Easy) ---
    print("--- STARTING LEVEL 1: FIXED AIF ---")
    # Increased steps to 10000
    model_fixed, losses_fixed = train_model(mode="fixed", steps=10000)
    
    # --- LEVEL 2: Variable AIF & Time (Hard) ---
    # print("\n--- STARTING LEVEL 2: VARIABLE AIF/TIME ---")
    # # We can continue training the same model or start fresh. 
    # # Here we start fresh to see the difficulty difference.
    # model_var, losses_var = train_model(mode="variable", steps=2000)
    model_var = model_fixed  # Placeholder for actual variable model
    
    # --- Plotting Results ---
    plt.figure(figsize=(15, 6))
    
    # Plot Loss Curves
    plt.subplot(1, 2, 1)
    losses_np = np.array(losses_fixed)
    if losses_np.ndim == 2:
        plt.plot(losses_np[:, 0], label="Total Loss")
        plt.plot(losses_np[:, 1], label="NLL Loss")
        plt.plot(losses_np[:, 2], label="Physics Loss")
    else:
        plt.plot(losses_fixed, label="Total Loss")
        
    # plt.plot(losses_var, label="Variable AIF")
    plt.yscale('symlog') # Use symlog to handle negative NLL values
    plt.title("Training Convergence")
    plt.legend()
    
    # Plot a validation example from Variable Model
    model_var.eval()
    ds = PhysicsDataset(batch_size=1, fixed_aif=False, variable_time=True)
    myo, aif, time, truth = next(iter(ds))
    
    with torch.no_grad():
        # MDN Output
        mu, sigma, pi = model_var(myo.to(model_var.input_proj.weight.device), 
                                  aif.to(model_var.input_proj.weight.device), 
                                  time.to(model_var.input_proj.weight.device))
        
        # Expected Value for visualization
        # mu is in [0, 1], need to scale back
        from models import scale_params
        mu_phys = scale_params(mu, model_var.input_proj.weight.device)
        pred_params = torch.sum(pi * mu_phys, dim=2)
    
    # Visualize the fit
    # We regenerate the curve using the PREDICTED parameters to see if it matches input
    pred_curve = batched_calculate_2cxm(pred_params.cpu(), time, aif)
    
    plt.subplot(1, 2, 2)
    plt.plot(time[0], myo[0], 'k.', label="Noisy Input")
    plt.plot(time[0], pred_curve[0], 'r-', linewidth=2, label="Transformer Pred (Exp)")
    plt.title(f"True F={truth[0,0]:.2f} | Pred F={pred_params[0,0]:.2f}")
    plt.legend()
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15) # Ensure labels are not cut off
    plt.show()