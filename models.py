import torch
import torch.nn as nn
import os
import math
from physics import batched_calculate_2cxm

# Define physical bounds for normalization
# Flow: [0, 5], Vp: [0, 1], Ve: [0, 1], PS: [0, 2]
BOUNDS = torch.tensor([
    [0.0, 5.0],   # Flow
    [0.0, 1.0],   # Vp
    [0.0, 1.0],   # Ve
    [0.0, 2.0]    # PS
])

def scale_params(params_01, device):
    """Convert [0,1] predictions back to physical units"""
    bounds = BOUNDS.to(device)
    min_b = bounds[:, 0]
    max_b = bounds[:, 1]
    
    # Reshape for broadcasting based on input dimension
    # Input is expected to be [Batch, 4, ...]
    if params_01.dim() == 3:
        # Case: [Batch, 4, K] (e.g., mu)
        min_b = min_b.view(1, 4, 1)
        max_b = max_b.view(1, 4, 1)
    elif params_01.dim() == 2:
        # Case: [Batch, 4] (e.g., expected_params)
        min_b = min_b.view(1, 4)
        max_b = max_b.view(1, 4)
        
    return min_b + params_01 * (max_b - min_b)

class MDNHead(nn.Module):
    def __init__(self, d_model, num_params=4, num_gaussians=5):
        super().__init__()
        self.num_params = num_params
        self.num_gaussians = num_gaussians
        
        # Increase hidden size (64 is too small for MDN)
        self.z_h = nn.Sequential(
            nn.Linear(d_model, 128), 
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        self.mdn = nn.Linear(128, num_params * num_gaussians * 3)
        
        # --- INITIALIZATION TRICK ---
        # Initialize biases to encourage exploration
        # 0 for means, +inv_softplus(1.0) for sigmas, 0 for weights
        self.mdn.bias.data.fill_(0)
        # Reshape bias to access sigma columns and set them high
        bias_view = self.mdn.bias.view(num_params, num_gaussians, 3)
        bias_view[:, :, 1].data.fill_(1.0) # Pre-softplus 1.0 -> Sigma ~ 1.3
        self.mdn.bias.data = bias_view.view(-1)

    def forward(self, x):
        batch_size = x.shape[0]
        out = self.mdn(self.z_h(x))
        out = out.view(batch_size, self.num_params, self.num_gaussians, 3)
        
        # 1. Means: Sigmoid -> [0, 1] range (Normalized Params)
        mu = torch.sigmoid(out[..., 0]) 
        
        # 2. Sigma: Softplus -> Positive
        # Increased floor to 0.01 (1% of range) to prevent collapse
        sigma = nn.functional.softplus(out[..., 1]) + 0.01
        
        # 3. Pi: Softmax
        pi = torch.softmax(out[..., 2], dim=2)
        
        return mu, sigma, pi

class PhysicsGuidedMDNLoss(nn.Module):
    def __init__(self, lambda_physics=1.0, beta_sigma=0.1, beta_pi=0.01):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.beta_sigma = beta_sigma # Controls how hard we penalize sharp peaks
        self.beta_pi = beta_pi       # Controls how hard we penalize single-mode collapse
        self.mse = nn.MSELoss()

    def forward(self, mu, sigma, pi, target_params, myo_noisy, time, aif):
        """
        mu, sigma, pi: [Batch, 4, K] (Normalized [0,1])
        target_params: [Batch, 4] (Physical Units)
        myo_noisy, time, aif: [Batch, T]
        """
        device = target_params.device
        bounds = BOUNDS.to(device)
        
        # --- Term A: Negative Log-Likelihood (NLL) ---
        # Normalize Ground Truth to [0, 1] for NLL Loss
        min_b = bounds[:, 0]
        max_b = bounds[:, 1]
        target_01 = (target_params - min_b) / (max_b - min_b)
        
        # Expand targets for broadcasting: [Batch, 4, 1]
        y = target_01.unsqueeze(2)
        
        # Log-Likelihood of each component: log(N(y | mu, sigma))
        var = sigma ** 2
        log_scale = torch.log(sigma)
        log_prob_components = -0.5 * ((y - mu)**2) / var - log_scale - 0.5 * math.log(2 * math.pi)
        
        # Weighted Log-Prob: log(pi) + log_prob_component
        log_weighted = torch.log(pi + 1e-8) + log_prob_components
        
        # Sum over Gaussians (dim=2) -> log probability per parameter
        log_prob_per_param = torch.logsumexp(log_weighted, dim=2) # [Batch, 4]
        
        # --- NEW: Apply Importance Weights ---
        # Flow, Vp, Ve, PS
        # Boost Vp (index 1) and Ve (index 2)
        param_weights = torch.tensor([0.1, 5.0, 3.0, 1.0], device=target_params.device).view(1, 4)
        
        # Weighted Sum
        log_prob_total = torch.sum(log_prob_per_param * param_weights, dim=1) # [Batch]
        
        nll_loss = -torch.mean(log_prob_total)
        
        # --- Term B: Physics Reconstruction Loss ---
        # Expected Value in [0, 1] space
        expected_params_01 = torch.sum(pi * mu, dim=2) # [Batch, 4]
        
        # Scale predicted mu back to physics units for Reconstruction Loss
        expected_params_phys = scale_params(expected_params_01, device)
        
        # Reconstruct curve
        reconstructed_curve = batched_calculate_2cxm(expected_params_phys, time, aif)
        
        # LOG-MSE: Add small epsilon to avoid log(0)
        # This balances the gradients so the "tail" (Vp/Ve) is as important as the "peak" (Flow)
        log_recon = torch.log(torch.abs(reconstructed_curve) + 1.0)
        log_input = torch.log(torch.abs(myo_noisy) + 1.0)
        
        physics_loss = self.mse(log_recon, log_input)
                
        # 1. Sigma Penalty: Penalize small variances
        # We want to maximize log(sigma), so we minimize -log(sigma)
        sigma_penalty = -torch.mean(torch.log(sigma + 1e-6))
        
        # 2. Pi Entropy: Penalize collapsing to single gaussian
        # Entropy H(pi) = -sum(pi * log(pi))
        # We want to maximize entropy, so we minimize -H(pi) = sum(pi * log(pi))
        pi_entropy = torch.mean(torch.sum(pi * torch.log(pi + 1e-8), dim=2))
        
        # Total Regularization
        reg_loss = (self.beta_sigma * sigma_penalty) + (self.beta_pi * pi_entropy)
        
        # Total Loss
        total_loss = nll_loss + (self.lambda_physics * physics_loss) + reg_loss
        
        return total_loss, nll_loss, physics_loss

class FourierTimeEmbedding(nn.Module):
    def __init__(self, d_model, scale=10.0):
        super().__init__()
        self.d_model = d_model
        self.scale = scale
        # Use register_buffer so it moves to GPU automatically but isn't a "Parameter"
        self.register_buffer('B', torch.randn(1, d_model // 2) * scale) 

    def forward(self, t):
        # t: [Batch, T] -> [Batch, T, 1]
        # self.B is automatically on the same device as the module
        t_proj = (2 * torch.pi * t.unsqueeze(-1)) @ self.B 
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)

class ParameterEstimatorTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=4, num_params=4, num_gaussians=5):
        super().__init__()
        
        # 1. Embeddings
        # Input has 2 channels (AIF, Myo) -> Project to d_model
        self.input_proj = nn.Linear(2, d_model)
        self.time_embed = FourierTimeEmbedding(d_model)
        
        # 2. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dim_feedforward=512)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 3. Output Head (MDN)
        self.head = MDNHead(d_model, num_params=num_params, num_gaussians=num_gaussians)
        
        # 4. Global Average Pooling token (Learned)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, myo, aif, time):
        # myo, aif, time: [Batch, T]
        
        # Stack inputs: [Batch, T, 2]
        x = torch.stack([myo, aif], dim=-1)
        
        # Project + Add Time Embedding
        x_emb = self.input_proj(x) + self.time_embed(time)
        
        # Append CLS token for pooling
        b_size = x.shape[0]
        cls_tokens = self.cls_token.expand(b_size, -1, -1)
        x_final = torch.cat((cls_tokens, x_emb), dim=1)
        
        # Pass through Transformer
        x_out = self.transformer(x_final)
        
        # Take the first token (CLS) as the summary
        summary_vector = x_out[:, 0, :]
        
        # Predict parameters (MDN outputs)
        mu, sigma, pi = self.head(summary_vector)
        return mu, sigma, pi

    def save(self, path):
        """Save model state dictionary."""
        directory = os.path.dirname(path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(self.state_dict(), path)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path, device='cpu', **kwargs):
        """Load model from state dictionary."""
        model = cls(**kwargs)
        model.load_state_dict(torch.load(path, map_location=device))
        model.to(device)
        print(f"Model loaded from {path}")
        return model