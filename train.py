import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from physics import PhysicsDataset, visualize_results, batched_calculate_2cxm, visualize_dataset
from models import ParameterEstimatorTransformer

# ==========================================
# 4. Training Engine
# ==========================================

def train_model(mode="fixed", steps=2000, load_path=None):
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
    
    dataset = PhysicsDataset(batch_size=64, fixed_aif=fixed, variable_time=variable_time)
    
    # Visualize dataset before training
    visualize_dataset(dataset, save_path=f"dataset_sample_{mode}.png")
    
    if load_path and os.path.exists(load_path):
        model = ParameterEstimatorTransformer.load(load_path, device=device)
        print(f"Resuming training from {load_path}")
    else:
        model = ParameterEstimatorTransformer().to(device)
        print("Starting training from scratch")
        
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()
    
    loss_history = []
    
    # Training Loop
    iter_data = iter(dataset)
    
    for step in range(steps):
        myo, aif, time, target_params = next(iter_data)
        
        # Move to GPU
        myo, aif, time, target_params = myo.to(device), aif.to(device), time.to(device), target_params.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        preds = model(myo, aif, time)
        
        # Loss (Log space is often stable for PK params, but MSE is fine for start)
        loss = loss_fn(preds, target_params)
        
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        
        if step % 500 == 0:
            print(f"Step {step}: Loss = {loss.item():.6f}")
            visualize_results(model, step, save_dir=f"results_{mode}")
            model.save(f"checkpoints/{mode}_model_step_{step}.pth")
            
            # Save loss history
            np.save(f"results_{mode}/loss_history.npy", np.array(loss_history))

    # Save final loss history
    np.save(f"results_{mode}/loss_history.npy", np.array(loss_history))
    
    # Final visualization
    visualize_results(model, steps, save_dir=f"results_{mode}")
    
    return model, loss_history

# ==========================================
# 5. Run & Visualize
# ==========================================

if __name__ == "__main__":
    import os
    
    # --- LEVEL 1: Fixed AIF (Easy) ---
    print("--- STARTING LEVEL 1: FIXED AIF ---")
    # Set load_path to a file path to resume, e.g., "checkpoints/fixed_model_step_1000.pth"
    model_fixed, losses_fixed = train_model(mode="fixed", steps=3000, load_path=None)
    
    # --- LEVEL 2: Variable AIF & Time (Hard) ---
    print("\n--- STARTING LEVEL 2: VARIABLE AIF/TIME ---")
    # We can continue training the same model or start fresh. 
    # Here we start fresh to see the difficulty difference.
    model_var, losses_var = train_model(mode="variable", steps=3000, load_path=None)

# ==========================================
# 5. Run & Visualize
# ==========================================

if __name__ == "__main__":
    
    # --- LEVEL 1: Fixed AIF (Easy) ---
    print("--- STARTING LEVEL 1: FIXED AIF ---")
    model_fixed, losses_fixed = train_model(mode="fixed", steps=1000)
    
    # --- LEVEL 2: Variable AIF & Time (Hard) ---
    # print("\n--- STARTING LEVEL 2: VARIABLE AIF/TIME ---")
    # # We can continue training the same model or start fresh. 
    # # Here we start fresh to see the difficulty difference.
    # model_var, losses_var = train_model(mode="variable", steps=2000)
    model_var = model_fixed  # Placeholder for actual variable model
    
    # --- Plotting Results ---
    plt.figure(figsize=(12, 5))
    
    # Plot Loss Curves
    plt.subplot(1, 2, 1)
    plt.plot(losses_fixed, label="Fixed AIF")
    # plt.plot(losses_var, label="Variable AIF")
    plt.yscale('log')
    plt.title("Training Convergence")
    plt.legend()
    
    # Plot a validation example from Variable Model
    model_var.eval()
    ds = PhysicsDataset(batch_size=1, fixed_aif=False, variable_time=True)
    myo, aif, time, truth = next(iter(ds))
    
    with torch.no_grad():
        pred_params = model_var(myo.to(model_var.input_proj.weight.device), 
                                aif.to(model_var.input_proj.weight.device), 
                                time.to(model_var.input_proj.weight.device))
    
    # Visualize the fit
    # We regenerate the curve using the PREDICTED parameters to see if it matches input
    pred_curve = batched_calculate_2cxm(pred_params.cpu(), time, aif)
    
    plt.subplot(1, 2, 2)
    plt.plot(time[0], myo[0], 'k.', label="Noisy Input")
    plt.plot(time[0], pred_curve[0], 'r-', linewidth=2, label="Transformer Pred")
    plt.title(f"True F={truth[0,0]:.2f} | Pred F={pred_params[0,0]:.2f}")
    plt.legend()
    
    plt.tight_layout()
    plt.show()