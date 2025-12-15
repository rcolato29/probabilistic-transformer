import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
import pytensor.tensor as pt
import pytensor
import torch
from physics import SimulatedDRO, batched_calculate_2cxm

# ==========================================
# 1. Physics & Forward Model (PyTensor)
# ==========================================

def make_toeplitz_matrix(aif, dt):
    """
    Creates a lower triangular Toeplitz matrix for convolution.
    C = A * R * dt
    """
    n = len(aif)
    # Create Toeplitz matrix
    # Row i contains [aif[i], aif[i-1], ..., aif[0], 0, ...]
    # But standard convolution is sum(x[j] * h[i-j])
    # Here we want sum(AIF[i-j] * R[j])
    
    matrix = np.zeros((n, n))
    for i in range(n):
        matrix[i, :i+1] = aif[i::-1] # AIF reversed up to i
        
    return matrix * dt

def analytical_2cxm_pytensor(flow, vp, ve, ps, time_tensor, aif_toeplitz):
    """
    PyTensor implementation of the 2CXM analytical solution.
    
    Args:
        flow, vp, ve, ps: Scalar or Tensor variables (N_voxels,)
        time_tensor: Tensor (T,)
        aif_toeplitz: Tensor (T, T) - Precomputed convolution matrix
    """
    # Ensure inputs are broadcastable
    # If inputs are (N,), we need to reshape for broadcasting with time (T,)
    # We want R to be (N, T)
    
    # 1. Phys -> TT params
    # Avoid division by zero with small epsilon
    eps = 1e-6
    tb = vp / (flow + eps)
    tp = vp / (ps + flow + eps)
    te = ve / (ps + eps)
    
    # 2. TT -> Model params
    sum_inv = (1.0 / tp) + (1.0 / te)
    prod_inv = (1.0 / tb) * (1.0 / te)
    
    discriminant = sum_inv**2 - 4.0 * prod_inv
    # Softplus or abs to ensure non-negative sqrt argument (numerical stability)
    sqrt_term = pt.sqrt(pt.maximum(discriminant, eps))
    
    k_m = 0.5 * (sum_inv - sqrt_term)
    k_p = 0.5 * (sum_inv + sqrt_term)
    
    # E = (k_p - 1/tb) / (k_p - k_m)
    # D = k_p - k_m
    denom = k_p - k_m + eps
    e_factor = (k_p - (1.0 / tb)) / denom
    
    # 3. Impulse Response R(t)
    # time_tensor is (T,)
    # params are (N,) -> reshape to (N, 1)
    k_m = k_m.dimshuffle(0, 'x')
    k_p = k_p.dimshuffle(0, 'x')
    e_factor = e_factor.dimshuffle(0, 'x')
    flow = flow.dimshuffle(0, 'x')
    
    # R(t) = Flow * [ E * exp(-k_m * t) + (1-E) * exp(-k_p * t) ]
    # Note: In physics.py, it used k_m and (k_m + delta). k_p = k_m + delta.
    # So exp(-(k_m + delta)t) is exp(-k_p * t).
    
    # time_tensor broadcasted to (1, T)
    t = time_tensor.dimshuffle('x', 0)
    
    exp_m = pt.exp(-k_m * t)
    exp_p = pt.exp(-k_p * t)
    
    residue = flow * (e_factor * exp_m + (1.0 - e_factor) * exp_p)
    # residue is (N, T)
    
    # 4. Convolution
    # C = AIF * R
    # We use the Toeplitz matrix approach: C.T = A * R.T
    # R is (N, T), A is (T, T)
    # We want output (N, T)
    # (A @ R.T).T = R @ A.T
    
    # aif_toeplitz is (T, T)
    # residue is (N, T)
    
    # Using dot product
    # result = pt.dot(residue, aif_toeplitz.T) 
    # But aif_toeplitz is lower triangular, so AIF[i-j].
    # Let's verify the matrix construction.
    # C[i] = sum_j A[i, j] * R[j]
    # So we want A @ R_vec.
    # If we have batch N, we want (A @ R.T).T
    
    concentration = pt.dot(residue, aif_toeplitz.T)
    
    return concentration

# ==========================================
# 3. PyMC Model
# ==========================================

def run_bayesian_inference(data):
    grid_size = data['grid_size']
    N = grid_size * grid_size
    time = data['time']
    A_mat = data['A_mat']
    y_obs = data['curves_noisy']
    noise_std_est = data['noise_std'] # Assume we know or estimate noise level
    
    print(f"Building PyMC model for {grid_size}x{grid_size} grid...")
    
    with pm.Model() as model:
        # --- Hyperpriors ---
        # Flow population distribution
        mu_flow = pm.Normal("mu_flow", mu=2.0, sigma=1.0)
        sigma_flow = pm.HalfNormal("sigma_flow", sigma=1.0)
        
        # PS population distribution
        mu_ps = pm.Normal("mu_ps", mu=1.0, sigma=0.5)
        sigma_ps = pm.HalfNormal("sigma_ps", sigma=0.5)
        
        # --- Voxel-wise Priors ---
        # Flow: Hierarchical + Spatial Prior will be added later
        # We define Flow as a flat vector first
        # Use LogNormal or TruncatedNormal to ensure positivity
        # LogNormal is good for flows
        flow = pm.LogNormal("flow", mu=pt.log(mu_flow), sigma=sigma_flow, shape=N)
        
        # PS: Hierarchical
        ps = pm.LogNormal("ps", mu=pt.log(mu_ps), sigma=sigma_ps, shape=N)
        
        # Vp, Ve: Weakly informative (0-1 bounds)
        # Beta is good for fractions
        vp = pm.Beta("vp", alpha=2, beta=10, shape=N) # Expecting low Vp ~0.1-0.2
        ve = pm.Beta("ve", alpha=2, beta=5, shape=N)  # Expecting Ve ~0.2-0.5
        
        # --- Spatial Prior (GGMRF / Laplace) ---
        # Reshape flow to grid for spatial calculation
        flow_grid = flow.reshape((grid_size, grid_size))
        
        # Calculate differences
        diff_h = flow_grid[:, :-1] - flow_grid[:, 1:]
        diff_v = flow_grid[:-1, :] - flow_grid[1:, :]
        
        # Sum of absolute differences (L1 norm -> Laplace prior)
        total_variation = pt.sum(pt.abs(diff_h)) + pt.sum(pt.abs(diff_v))
        
        # Lambda hyperparameter for spatial regularization strength
        lambda_spatial = pm.HalfNormal("lambda_spatial", sigma=1.0)
        
        # Add Potential to log-likelihood
        # P(theta) ~ exp(-lambda * TV)
        # log P(theta) ~ -lambda * TV
        pm.Potential("spatial_prior", -lambda_spatial * total_variation)
        
        # --- Forward Model ---
        # Convert inputs to PyTensor constants where needed
        # Use pm.Data for data container (works for both mutable and constant in newer versions if ConstantData fails)
        try:
            time_pt = pm.ConstantData("time", time)
            A_mat_pt = pm.ConstantData("A_mat", A_mat)
        except AttributeError:
            # Fallback for versions where ConstantData might be missing or named differently
            time_pt = pm.Data("time", time)
            A_mat_pt = pm.Data("A_mat", A_mat)
        
        # Calculate expected curves
        # Note: analytical_2cxm_pytensor expects (N,) inputs
        curves_est = analytical_2cxm_pytensor(flow, vp, ve, ps, time_pt, A_mat_pt)
        
        # --- Likelihood ---
        # Robust Student-T or Normal
        # Using Normal for simplicity as per spec
        pm.Normal("obs", mu=curves_est, sigma=noise_std_est, observed=y_obs)
        
        # --- Inference ---
        print("Sampling...")
        # Using NUTS
        # Reduced chains/draws for speed in this demo, but enough to show convergence
        trace = pm.sample(draws=500, tune=500, chains=2, target_accept=0.9, progressbar=True)
        
    return trace

# ==========================================
# 4. Main Execution & Plotting
# ==========================================

if __name__ == "__main__":
    # 1. Generate Data using SimulatedDRO
    # Use small steps to keep grid size manageable for MCMC (e.g., 10x10 = 100 voxels)
    # steps=(flow, ps, vp, ve)
    # Let's try to get ~100 voxels. 
    # 3 * 3 * 3 * 3 = 81 voxels.
    dro = SimulatedDRO(snr=20.0, steps=(5, 5, 5, 5))
    time, aif, myo_grid, params_grid = dro.create_dro()
    
    # Extract dimensions
    H, W, T = myo_grid.shape
    N = H * W
    print(f"Generated DRO Grid: {H}x{W} = {N} voxels")
    
    # Flatten
    myo_flat = myo_grid.reshape(N, T)
    params_flat = params_grid.reshape(N, 4)
    
    # Calculate A_mat
    dt = time[1] - time[0]
    # Ensure aif is 1D for Toeplitz construction
    if aif.ndim > 1:
        aif = aif.flatten()
    A_mat = make_toeplitz_matrix(aif, dt)
    
    # Estimate Noise Std (Peak-based SNR 20)
    # SimulatedDRO uses: noise_std = peak / 10^(20/20) = peak / 10
    # We can calculate per-voxel noise std
    peak = np.max(myo_flat, axis=1) # [N]
    noise_std_est = peak / 10.0
    noise_std_est = noise_std_est.reshape(-1, 1) # [N, 1] for broadcasting
    
    # Prepare data dict
    data = {
        'time': time,
        'aif': aif,
        'A_mat': A_mat,
        'flow_gt': params_grid[:, :, 0], # Flow map
        'curves_noisy': myo_flat,
        'noise_std': noise_std_est, # Vector [N]
        'grid_size': H
    }
    
    # Visualize Ground Truth
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(data['flow_gt'], cmap='viridis')
    plt.colorbar(label='Flow (ml/min/g)')
    plt.title("Ground Truth Flow Map (DRO)")
    
    plt.subplot(1, 2, 2)
    plt.plot(data['time'], data['aif'], 'k--', label='AIF')
    plt.plot(data['time'], data['curves_noisy'][0], 'r-', alpha=0.5, label='Voxel 0')
    plt.plot(data['time'], data['curves_noisy'][-1], 'b-', alpha=0.5, label='Last Voxel')
    plt.legend()
    plt.title("Signal Curves")
    plt.tight_layout()
    plt.savefig("bayesian_data_setup.png")
    print("Saved data setup to bayesian_data_setup.png")
    
    # 2. Run Inference
    trace = run_bayesian_inference(data)
    
    # 3. Analyze Results
    param_names = ["flow", "vp", "ve", "ps"]
    display_names = ["Flow", "Vp", "Ve", "PS"]
    
    # Extract posterior means
    posteriors = {}
    print("Extracting posterior means...")
    for p in param_names:
        posteriors[p] = az.summary(trace, var_names=[p])["mean"].values.reshape(H, W)
        
    # Plot Comparison (4 rows x 3 columns)
    fig, axes = plt.subplots(4, 3, figsize=(15, 20))
    
    for i, p_name in enumerate(param_names):
        # GT
        gt_map = params_grid[:, :, i]
        vmin, vmax = gt_map.min(), gt_map.max()
        
        # Row i, Col 0: GT
        im0 = axes[i, 0].imshow(gt_map, cmap='viridis', vmin=vmin, vmax=vmax)
        axes[i, 0].set_title(f"GT {display_names[i]}")
        plt.colorbar(im0, ax=axes[i, 0])
        
        # Row i, Col 1: Bayesian Mean
        est_map = posteriors[p_name]
        im1 = axes[i, 1].imshow(est_map, cmap='viridis', vmin=vmin, vmax=vmax)
        axes[i, 1].set_title(f"Bayesian {display_names[i]}")
        plt.colorbar(im1, ax=axes[i, 1])
        
        # Row i, Col 2: Error
        diff = np.abs(gt_map - est_map)
        im2 = axes[i, 2].imshow(diff, cmap='hot')
        axes[i, 2].set_title(f"Abs Error {display_names[i]}")
        plt.colorbar(im2, ax=axes[i, 2])
    
    plt.tight_layout()
    plt.savefig("bayesian_results.png")
    print("Saved results to bayesian_results.png")
    
    # Plot trace for a specific voxel
    az.plot_trace(trace, var_names=["mu_flow", "lambda_spatial"])
    plt.savefig("bayesian_trace.png")
