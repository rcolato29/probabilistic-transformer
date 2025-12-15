import torch
import torch.nn as nn
import os

class ContinuousPositionalEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear = nn.Linear(1, d_model)
        self.activation = nn.SiLU()
    
    def forward(self, time_steps):
        # time_steps: [Batch, T] -> [Batch, T, 1]
        return self.activation(self.linear(time_steps.unsqueeze(-1)))

class ParameterEstimatorTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=4):
        super().__init__()
        
        # 1. Embeddings
        # Input has 2 channels (AIF, Myo) -> Project to d_model
        self.input_proj = nn.Linear(2, d_model)
        self.time_embed = ContinuousPositionalEmbedding(d_model)
        
        # 2. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dim_feedforward=512)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 3. Output Head (Estimating 4 params)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
            nn.Softplus() # Enforce positivity! Important for physics.
        )
        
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
        
        # Predict parameters
        params = self.head(summary_vector)
        return params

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