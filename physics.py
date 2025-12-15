import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import IterableDataset, DataLoader
import os

# ==========================================
# 1. Physics & Kinetics (Your Code + Fixes)
# ==========================================

def gaussian_exp_aif(time, arrival_time=1.0, width=0.5, amplitude=5.0, decay=0.5):
    """
    Standard Parker-like AIF approximation for simulation.
    Batched or single.
    """
    # Ensure dimensions for broadcasting if batched
    if time.dim() == 1:
        time = time.unsqueeze(0) # [1, T]
    if isinstance(arrival_time, torch.Tensor) and arrival_time.dim() == 1:
        arrival_time = arrival_time.unsqueeze(1) # [B, 1]
        width = width.unsqueeze(1)
        amplitude = amplitude.unsqueeze(1)
        decay = decay.unsqueeze(1)

    # Gaussian upslope
    gaussian = amplitude * torch.exp(-((time - arrival_time)**2) / (2 * width**2))
    # Exponential decay tail (simplified)
    sigmoid = 1 / (1 + torch.exp(-10 * (time - arrival_time))) # Soft switch
    decay_curve = amplitude * torch.exp(-decay * (time - arrival_time)) * sigmoid
    
    # Blend them (Just a heuristic for a realistic shape)
    aif = gaussian * (1 - sigmoid) + decay_curve
    return aif

def tt_params_to_model_params(tb, tp, te):
    discriminant = (1.0 / tp + 1.0 / te)**2 - 4.0 * (1.0 / tb) * (1.0 / te)
    sqrt_term = torch.sqrt(torch.clamp(discriminant, min=1e-7)) # Clamp for stability
    k_m = 0.5 * (1.0 / tp + 1.0 / te - sqrt_term)
    k_p = 0.5 * (1.0 / tp + 1.0 / te + sqrt_term)
    e = (k_p - 1.0 / tb) / (k_p - k_m)
    d = k_p - k_m
    return d, e, k_m

def phys_params_to_tt_params(f, vp, ve, perm_surf):
    tb = vp / f
    tp = vp / (perm_surf + f)
    te = ve / perm_surf
    return tb, tp, te

def batch_conv_full(signal, kernel):
    # Signal: [B, T], Kernel: [B, T]
    # We use grouped convolution to do batch-wise convs
    b_size = signal.shape[0]
    
    # Reshape for conv1d: Input=[1, B, T], Weight=[B, 1, T] (flipped)
    # This treats the batch as "channels" to compute them all in parallel
    signal_in = signal.view(1, b_size, -1) 
    
    # Flip kernel for convolution
    kernel_flip = kernel.flip(-1).view(b_size, 1, -1)
    
    # Padding
    pad = kernel.shape[-1] - 1
    signal_padded = torch.nn.functional.pad(signal_in, (pad, pad))
    
    # Grouped conv: groups=b_size ensures each batch item convolved only with its own kernel
    out = torch.nn.functional.conv1d(signal_padded, kernel_flip, groups=b_size)
    return out.view(b_size, -1)

def batched_calculate_2cxm(parameters, time, AIF):
    """
    Args:
        parameters: [B, 4] (flow, vp, ve, ps)
        time: [B, T] or [T]
        AIF: [B, T] or [T]
    """
    if time.dim() == 1: time = time.unsqueeze(0).repeat(parameters.shape[0], 1)
    if AIF.dim() == 1: AIF = AIF.unsqueeze(0).repeat(parameters.shape[0], 1)
        
    flow, vol_p, vol_e, ps = parameters[:, 0], parameters[:, 1], parameters[:, 2], parameters[:, 3]
    
    Tb, Tp, Te = phys_params_to_tt_params(flow, vol_p, vol_e, ps)
    delta, E, km = tt_params_to_model_params(Tb, Tp, Te)
    
    dt = time[:, 1] - time[:, 0]
    dt = dt.unsqueeze(1) # [B, 1]

    km = km.unsqueeze(-1)
    delta = delta.unsqueeze(-1)
    E = E.unsqueeze(-1)
    flow = flow.unsqueeze(-1)

    exp_term1 = torch.exp(-km * time)
    exp_term2 = torch.exp(-((km + delta) * time))
    
    conv_term1 = batch_conv_full(exp_term1, AIF)
    conv_term2 = batch_conv_full(exp_term2, AIF)
    
    # Slice to original length
    T = time.shape[-1]
    conv_term1 = conv_term1[:, :T]
    conv_term2 = conv_term2[:, :T]
    
    result = dt * flow * (E * conv_term1 + (1 - E) * conv_term2)
    return result

# ==========================================
# 2. Numpy Implementation & LSE
# ==========================================

def fit_least_squares_batched(time, aif, myo_noisy, steps=100, lr=0.05):
    """
    Batched LSE using PyTorch optimization.
    Args:
        time: [T] or [N, T] tensor
        aif: [T] or [N, T] tensor
        myo_noisy: [N, T] tensor
    Returns:
        params: [N, 4] tensor
    """
    N = myo_noisy.shape[0]
    device = myo_noisy.device
    
    # Initial guess: flow=1.0, vp=0.1, ve=0.1, ps=0.5
    init_vals = torch.tensor([1.0, 0.1, 0.1, 0.5], device=device).unsqueeze(0).repeat(N, 1)
    params = init_vals.clone().detach().requires_grad_(True)
    
    optimizer = torch.optim.Adam([params], lr=lr)
    
    # Ensure time/aif are batched
    if time.dim() == 1:
        time = time.unsqueeze(0).repeat(N, 1)
    elif time.dim() == 2 and time.shape[0] == 1:
        time = time.repeat(N, 1)

    if aif.dim() == 1:
        aif = aif.unsqueeze(0).repeat(N, 1)
    elif aif.dim() == 2 and aif.shape[0] == 1:
        aif = aif.repeat(N, 1)
        
    for _ in range(steps):
        optimizer.zero_grad()
        
        # Enforce constraints: params must be positive.
        curr_params = torch.nn.functional.softplus(params)
        
        preds = batched_calculate_2cxm(curr_params, time, aif)
        
        loss = torch.nn.functional.mse_loss(preds, myo_noisy)
        loss.backward()
        optimizer.step()
        
    return torch.nn.functional.softplus(params).detach()

class SimulatedDRO:
    def __init__(self,
                 snr=20.0, # Reasonable SNR
                 t_start=0.0,
                 t_intval=0.02,
                 t_end=10.0,
                 flow=(0.5, 3.0),
                 vp=(0.05, 0.3),
                 ve=(0.1, 0.5),
                 ps=(0.1, 1.5)):

        self.snr = snr
        self.t_start = t_start
        self.t_intval = t_intval
        self.t_end = t_end

        self.flow = flow
        self.ps = ps
        self.vp = vp
        self.ve = ve

        # Grid size
        self.flowstep = 10
        self.psstep = 10
        self.vpstep = 5
        self.vestep = 5

    def create_dro(self):
        # Create parameter grid
        flowvec = np.linspace(self.flow[0], self.flow[1], self.flowstep)
        psvec = np.linspace(self.ps[0], self.ps[1], self.psstep)
        vpvec = np.linspace(self.vp[0], self.vp[1], self.vpstep)
        vevec = np.linspace(self.ve[0], self.ve[1], self.vestep)

        # Meshgrid-like structure
        # We want a 2D image where pixels vary in params. 
        # Let's make a simple 2D grid where X axis varies Flow/PS and Y axis varies Vp/Ve
        # Or just a flat list of all combinations reshaped into a square-ish image.
        
        # Total combinations
        total_pixels = self.flowstep * self.psstep * self.vpstep * self.vestep
        side = int(np.sqrt(total_pixels))
        
        # Generate all combinations
        # This is a bit simplified to just get a grid of parameters
        # Let's just vary Flow and PS mainly for visualization if we want a 2D map
        # But the user asked for "different pixels to be different combinations of these parameters"
        
        # Let's create a grid where:
        # Rows vary Flow and Vp
        # Cols vary PS and Ve
        
        # Simplified: 4 quadrants? Or just random?
        # Let's do a systematic variation.
        
        # Create a list of all params
        params_list = []
        for f in flowvec:
            for p in psvec:
                for v_p in vpvec:
                    for v_e in vevec:
                        params_list.append([f, v_p, v_e, p])
        
        params_arr = np.array(params_list) # [N, 4]
        
        # Reshape to square-ish
        N = len(params_arr)
        side = int(np.ceil(np.sqrt(N)))
        # Pad if needed
        pad = side * side - N
        if pad > 0:
            params_arr = np.concatenate([params_arr, np.zeros((pad, 4))], axis=0)
            
        params_grid = params_arr.reshape(side, side, 4)
        
        # Time
        time = np.arange(self.t_start, self.t_end, self.t_intval)
        
        # AIF (Fixed for DRO)
        aif_torch = gaussian_exp_aif(torch.tensor(time, dtype=torch.float32))
        aif = aif_torch.numpy()
        
        # Generate Curves (Batch)
        params_flat_torch = torch.tensor(params_arr, dtype=torch.float32)
        time_torch = torch.tensor(time, dtype=torch.float32).unsqueeze(0).repeat(len(params_arr), 1)
        # aif_torch is [1, T], so we just repeat it to [N, T]
        aif_batch = aif_torch.repeat(len(params_arr), 1)
        
        with torch.no_grad():
            myo_clean = batched_calculate_2cxm(params_flat_torch, time_torch, aif_batch)
            
        # Add noise
        myo = myo_clean.numpy()
        if self.snr > 0:
            # Add noise based on peak signal or mean signal
            # SNR = 20log10(Signal/Noise) -> Noise = Signal / 10^(SNR/20)
            signal_power = np.mean(myo**2)
            noise_power = signal_power / (10**(self.snr/10))
            noise = np.random.normal(0, np.sqrt(noise_power), myo.shape)
            myo += noise
            
        # Reshape curves
        myo_grid = myo.reshape(side, side, -1)
        
        return time, aif, myo_grid, params_grid

class PhysicsDataset(IterableDataset):
    def __init__(self, batch_size=64, fixed_aif=True, variable_time=False, t_len=50):
        self.batch_size = batch_size
        self.fixed_aif = fixed_aif
        self.variable_time = variable_time
        self.t_len = t_len

    def __iter__(self):
        while True:
            # Generate random parameters
            # flow: [0.001, 4], vp: [0.001, 0.4], ve: [0.001, 0.6], ps: [0.001, 2]
            flow = torch.rand(self.batch_size) * 4.0
            vp = torch.rand(self.batch_size) * 0.4
            ve = torch.rand(self.batch_size) * 0.6
            ps = torch.rand(self.batch_size) * 2.0
            params = torch.stack([flow, vp, ve, ps], dim=1)

            # Time
            if self.variable_time:
                t_max = 10.0 + torch.rand(1).item() * 5.0
                time = torch.linspace(0, t_max, self.t_len).unsqueeze(0).repeat(self.batch_size, 1)
            else:
                time = torch.linspace(0, 10.0, self.t_len).unsqueeze(0).repeat(self.batch_size, 1)

            # AIF
            if self.fixed_aif:
                aif = gaussian_exp_aif(time, arrival_time=1.0, width=0.5, amplitude=5.0, decay=0.5)
            else:
                arrival = 0.5 + torch.rand(self.batch_size, 1) * 2.0
                width = 0.2 + torch.rand(self.batch_size, 1) * 0.8
                amp = 2.0 + torch.rand(self.batch_size, 1) * 8.0
                decay = 0.1 + torch.rand(self.batch_size, 1) * 1.0
                aif = gaussian_exp_aif(time, arrival_time=arrival, width=width, amplitude=amp, decay=decay)

            # Calculate Myo
            with torch.no_grad():
                myo = batched_calculate_2cxm(params, time, aif)
                
                # Add noise
                # Current noise level: 5% of the peak signal for each curve
                noise_level = 0.05 * myo.max(dim=1, keepdim=True)[0] # 5% noise
                noise = torch.randn_like(myo) * noise_level
                myo_noisy = myo + noise

            yield myo_noisy, aif, time, params

        def visualize_dataset(dataset, save_path="dataset_sample.png"):
            """
            Visualizes a few samples from the dataset to verify data generation.
            """
            print("Visualizing dataset samples...")
            
            # Get a batch
            iter_data = iter(dataset)
            myo, aif, time, params = next(iter_data)
            
            # Convert to numpy
            myo = myo.cpu().numpy()
            aif = aif.cpu().numpy()
            time = time.cpu().numpy()
            params = params.cpu().numpy()
            
            # Plot 4 samples
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            axes = axes.flatten()
            
            for i in range(4):
                ax = axes[i]
                t = time[i]
                
                # Plot AIF (scaled down for visibility if needed, or separate axis)
                ax.plot(t, aif[i], 'b--', label="AIF", alpha=0.6)
                
                # Plot Myo
                ax.plot(t, myo[i], 'r-', label="Myo (Noisy)", linewidth=2)
                ax.plot(t, myo[i], 'r.', markersize=5, alpha=0.5) # Add dots to show points
                
                # Title with params
                # params: flow, vp, ve, ps
                p = params[i]
                ax.set_title(f"Sample {i}\nFlow={p[0]:.2f}, Vp={p[1]:.2f}, Ve={p[2]:.2f}, PS={p[3]:.2f}")
                ax.legend()
                ax.grid(True)
                
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
            print(f"Saved dataset visualization to {save_path}")
            
            # Print stats
            print(f"Dataset Batch Stats:")
            print(f"  Myo Shape: {myo.shape}")
            print(f"  AIF Shape: {aif.shape}")
            print(f"  Time Shape: {time.shape}")
            print(f"  Params Shape: {params.shape}")
            print(f"  Myo Range: [{myo.min():.4f}, {myo.max():.4f}]")
            print(f"  AIF Range: [{aif.min():.4f}, {aif.max():.4f}]")

# Global cache for visualization
_VISUALIZATION_CACHE = {}

def visualize_results(model, step, save_dir="results"):
    """
    Visualizes the model predictions against the ground truth and LSE on a DRO.
    Saves the plot as an image.
    """
    global _VISUALIZATION_CACHE
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    # Check if we have cached DRO and LSE results
    if "dro" not in _VISUALIZATION_CACHE:
        print("Generating DRO and running LSE for visualization (First time only)...")
        dro = SimulatedDRO(snr=20.0)
        time, aif, myo_grid, params_gt = dro.create_dro()
        
        H, W, T = myo_grid.shape
        N = H * W
        myo_flat = myo_grid.reshape(N, T)
        
        # Run LSE
        print("Running LSE (Batched PyTorch)...")
        device = next(model.parameters()).device
        
        # Ensure correct dimensions for LSE
        # Ensure time/aif are batched
        # time: [T] -> [N, T]
        # aif: [1, T] -> [N, T]
        
        all_myo = torch.tensor(myo_flat, dtype=torch.float32).to(device)
        
        # Handle time
        time_t = torch.tensor(time, dtype=torch.float32).to(device)
        if time_t.dim() == 1:
            all_time = time_t.unsqueeze(0).repeat(N, 1)
        else:
            all_time = time_t.repeat(N, 1)
            
        # Handle AIF
        aif_t = torch.tensor(aif, dtype=torch.float32).to(device)
        if aif_t.dim() == 1:
            all_aif = aif_t.unsqueeze(0).repeat(N, 1)
        elif aif_t.dim() == 2 and aif_t.shape[0] == 1:
            all_aif = aif_t.repeat(N, 1)
        else:
            all_aif = aif_t
        
        params_lse_tensor = fit_least_squares_batched(all_time, all_aif, all_myo, steps=100)
        params_lse = params_lse_tensor.cpu().numpy().reshape(H, W, 4)
        
        _VISUALIZATION_CACHE["dro"] = (time, aif, myo_grid, params_gt)
        _VISUALIZATION_CACHE["lse"] = params_lse
    else:
        print("Using cached DRO and LSE results...")
        time, aif, myo_grid, params_gt = _VISUALIZATION_CACHE["dro"]
        params_lse = _VISUALIZATION_CACHE["lse"]
    
    H, W, T = myo_grid.shape
    N = H * W
    
    # Flatten for processing
    myo_flat = myo_grid.reshape(N, T)
    
    # 1. Model Prediction
    model.eval()
    device = next(model.parameters()).device
    
    # Batch processing for model to avoid OOM
    batch_size = 1024
    params_pred_list = []
    
    with torch.no_grad():
        for i in range(0, N, batch_size):
            batch_myo = torch.tensor(myo_flat[i:i+batch_size], dtype=torch.float32).to(device)
            # aif is [1, T] numpy array.
            # We want [B, T].
            # torch.tensor(aif) -> [1, T]
            # .repeat(B, 1) -> [B, T]
            batch_aif = torch.tensor(aif, dtype=torch.float32).repeat(batch_myo.shape[0], 1).to(device)
            batch_time = torch.tensor(time, dtype=torch.float32).unsqueeze(0).repeat(batch_myo.shape[0], 1).to(device)
            
            preds = model(batch_myo, batch_aif, batch_time)
            params_pred_list.append(preds.cpu().numpy())
            
    params_pred_flat = np.concatenate(params_pred_list, axis=0)
    params_pred = params_pred_flat.reshape(H, W, 4)
    
    # 3. Visualization
    param_names = ['Flow', 'Vp', 'Ve', 'PS']
    fig, axes = plt.subplots(4, 3, figsize=(15, 20))
    
    # Columns: GT, Model, LSE
    # Rows: Flow, Vp, Ve, PS
    
    for i, p_name in enumerate(param_names):
        # Determine common scale for this parameter
        vmin = np.min(params_gt[:, :, i])
        vmax = np.max(params_gt[:, :, i])
        
        # GT
        im0 = axes[i, 0].imshow(params_gt[:, :, i], vmin=vmin, vmax=vmax, cmap='viridis')
        axes[i, 0].set_title(f"GT {p_name}")
        plt.colorbar(im0, ax=axes[i, 0])
        
        # Model
        im1 = axes[i, 1].imshow(params_pred[:, :, i], vmin=vmin, vmax=vmax, cmap='viridis')
        axes[i, 1].set_title(f"Model {p_name}")
        plt.colorbar(im1, ax=axes[i, 1])
        
        # LSE
        im2 = axes[i, 2].imshow(params_lse[:, :, i], vmin=vmin, vmax=vmax, cmap='viridis')
        axes[i, 2].set_title(f"LSE {p_name}")
        plt.colorbar(im2, ax=axes[i, 2])
        
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"dro_comparison_step_{step:05d}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved visualization to {save_path}")
    model.train()

def visualize_dataset(dataset, save_path="dataset_sample.png"):
    """
    Visualizes a few samples from the dataset to verify data generation.
    """
    print("Visualizing dataset samples...")
    
    # Get a batch
    iter_data = iter(dataset)
    myo, aif, time, params = next(iter_data)
    
    # Convert to numpy
    myo = myo.cpu().numpy()
    aif = aif.cpu().numpy()
    time = time.cpu().numpy()
    params = params.cpu().numpy()
    
    # Plot 4 samples
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i in range(4):
        ax = axes[i]
        t = time[i]
        
        # Plot AIF (scaled down for visibility if needed, or separate axis)
        ax.plot(t, aif[i], 'b--', label="AIF", alpha=0.6)
        
        # Plot Myo
        ax.plot(t, myo[i], 'r-', label="Myo (Noisy)", linewidth=2)
        
        # Title with params
        # params: flow, vp, ve, ps
        p = params[i]
        ax.set_title(f"Sample {i}\nFlow={p[0]:.2f}, Vp={p[1]:.2f}, Ve={p[2]:.2f}, PS={p[3]:.2f}")
        ax.legend()
        ax.grid(True)
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved dataset visualization to {save_path}")
    
    # Print stats
    print(f"Dataset Batch Stats:")
    print(f"  Myo Shape: {myo.shape}")
    print(f"  AIF Shape: {aif.shape}")
    print(f"  Time Shape: {time.shape}")
    print(f"  Params Shape: {params.shape}")
    print(f"  Myo Range: [{myo.min():.4f}, {myo.max():.4f}]")
    print(f"  AIF Range: [{aif.min():.4f}, {aif.max():.4f}]")
