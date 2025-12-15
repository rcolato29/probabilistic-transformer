import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import arviz as az
import pymc as pm

from physics import SimulatedDRO, batched_calculate_2cxm, fit_least_squares_batched
from models import ParameterEstimatorTransformer, scale_params
from bayesian_perfusion import run_bayesian_inference, make_toeplitz_matrix

def compare_methods(checkpoint_path="checkpoints/fixed_model_step_9500.pth"):
    print(f"Loading model from {checkpoint_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        
    model = ParameterEstimatorTransformer.load(checkpoint_path, device=device)
    model.eval()
    
    # 1. Generate Data (Small Grid for Bayesian Feasibility)
    print("Generating Simulated DRO Data (9x9 grid)...")
    # 3 steps for each of 4 params -> 3^4 = 81 voxels
    dro = SimulatedDRO(snr=20.0, steps=(5, 5, 5, 5))
    time, aif, myo_grid, params_grid = dro.create_dro()
    
    H, W, T = myo_grid.shape
    N = H * W
    print(f"Grid Size: {H}x{W} = {N} voxels")
    
    # Flatten
    myo_flat = myo_grid.reshape(N, T)
    params_gt = params_grid.reshape(N, 4) # [Flow, Vp, Ve, PS]
    
    # ---------------------------------------------------------
    # Method 1: Transformer (My Model)
    # ---------------------------------------------------------
    print("Running Transformer Inference...")
    myo_tensor = torch.tensor(myo_flat, dtype=torch.float32).to(device)
    # AIF/Time need to be batched [N, T]
    # aif is likely [1, T] from DRO
    aif_tensor = torch.tensor(aif, dtype=torch.float32).to(device)
    if aif_tensor.dim() == 1:
        aif_tensor = aif_tensor.unsqueeze(0) # [1, T]
    if aif_tensor.shape[0] == 1:
        aif_tensor = aif_tensor.repeat(N, 1) # [N, T]
        
    time_tensor = torch.tensor(time, dtype=torch.float32).to(device)
    if time_tensor.dim() == 1:
        time_tensor = time_tensor.unsqueeze(0) # [1, T]
    if time_tensor.shape[0] == 1:
        time_tensor = time_tensor.repeat(N, 1) # [N, T]
    
    with torch.no_grad():
        mu, sigma, pi = model(myo_tensor, aif_tensor, time_tensor)
        # Scale mu
        mu_phys = scale_params(mu, device)
        # Expected Value
        preds_transformer = torch.sum(pi * mu_phys, dim=2).cpu().numpy() # [N, 4]
        
    # ---------------------------------------------------------
    # Method 2: Least Squares (LSE)
    # ---------------------------------------------------------
    print("Running Least Squares Inference...")
    # fit_least_squares_batched expects tensors
    preds_lse_tensor = fit_least_squares_batched(time_tensor, aif_tensor, myo_tensor, steps=100, lr=0.05)
    preds_lse = preds_lse_tensor.cpu().numpy() # [N, 4]
    
    # ---------------------------------------------------------
    # Method 3: Bayesian Inference
    # ---------------------------------------------------------
    print("Running Bayesian Inference (MCMC)...")
    # Prepare data dict
    dt = time[1] - time[0]
    if aif.ndim > 1: aif = aif.flatten()
    A_mat = make_toeplitz_matrix(aif, dt)
    
    # Estimate Noise
    peak = np.max(myo_flat, axis=1)
    noise_std_est = (peak / 10.0).reshape(-1, 1)
    
    data_bayes = {
        'time': time,
        'aif': aif,
        'A_mat': A_mat,
        'curves_noisy': myo_flat,
        'noise_std': noise_std_est,
        'grid_size': H # Assuming square
    }
    
    trace = run_bayesian_inference(data_bayes)
    
    # Extract Means
    print("Extracting Bayesian Posteriors...")
    # var_names in bayesian_perfusion.py: "flow", "vp", "ve", "ps"
    # Note: In bayesian_perfusion.py, variable names are lowercase: "flow", "vp", "ve", "ps"
    preds_bayes = np.zeros((N, 4))
    preds_bayes[:, 0] = az.summary(trace, var_names=["flow"])["mean"].values
    preds_bayes[:, 1] = az.summary(trace, var_names=["vp"])["mean"].values
    preds_bayes[:, 2] = az.summary(trace, var_names=["ve"])["mean"].values
    preds_bayes[:, 3] = az.summary(trace, var_names=["ps"])["mean"].values
    
    # ---------------------------------------------------------
    # Calculate MSE
    # ---------------------------------------------------------
    # params_gt is [N, 4] (Flow, Vp, Ve, PS)
    # All preds are [N, 4]
    
    methods = {
        "Transformer": preds_transformer,
        "Least Squares": preds_lse,
        "Bayesian": preds_bayes
    }
    
    param_names = ["Flow", "Vp", "Ve", "PS"]
    
    # Calculate Squared Errors for each voxel
    # errors[method][param] = [N] array of squared errors
    squared_errors = {m: {} for m in methods}
    
    for m_name, preds in methods.items():
        for i, p_name in enumerate(param_names):
            # Squared Error
            se = (preds[:, i] - params_gt[:, i]) ** 2
            squared_errors[m_name][p_name] = se
            
            # Print Mean MSE
            mse = np.mean(se)
            print(f"{m_name} - {p_name} MSE: {mse:.6f}")

    # ---------------------------------------------------------
    # Plotting Box Plots
    # ---------------------------------------------------------
    print("Plotting comparison...")
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    
    colors = ['#FF9999', '#66B2FF', '#99FF99'] # Red, Blue, Green
    
    for i, p_name in enumerate(param_names):
        ax = axes[i]
        
        # Prepare data for boxplot
        data_to_plot = [squared_errors[m][p_name] for m in methods.keys()]
        labels = list(methods.keys())
        
        # Box Plot
        bplot = ax.boxplot(data_to_plot, patch_artist=True, tick_labels=labels, showfliers=False)
        
        # Color
        for patch, color in zip(bplot['boxes'], colors):
            patch.set_facecolor(color)
            
        ax.set_title(f"{p_name} Squared Error Distribution")
        ax.set_ylabel("Squared Error")
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # Add mean marker
        means = [np.mean(d) for d in data_to_plot]
        ax.plot([1, 2, 3], means, 'kx', markersize=10, label='Mean MSE')
        if i == 0:
            ax.legend()

    plt.tight_layout()
    plt.savefig("method_comparison_boxplot.png")
    print("Saved comparison plot to method_comparison_boxplot.png")
    plt.show()

if __name__ == "__main__":
    # Check for checkpoint
    ckpt = "checkpoints/fixed_model_step_5000.pth"
    if not os.path.exists(ckpt):
        # Try to find the latest one
        ckpts = [f for f in os.listdir("checkpoints") if f.endswith(".pth") and "fixed" in f]
        if ckpts:
            # Sort by step number
            ckpts.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            ckpt = os.path.join("checkpoints", ckpts[-1])
            print(f"Default checkpoint not found, using latest: {ckpt}")
        else:
            print("No checkpoints found!")
            exit(1)
            
    compare_methods(ckpt)
