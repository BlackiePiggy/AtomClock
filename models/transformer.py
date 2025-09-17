"""
models/transformer.py
Transformer模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class TransformerEncoder(nn.Module):
    """轻量级Transformer编码器"""
    def __init__(self, d_model, n_heads=4, d_ff=256, n_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )
        
    def forward(self, x, mask=None):
        # 添加位置编码
        x = x * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        
        # Transformer编码
        output = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        return output

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation层"""
    def __init__(self, input_dim, condition_dim):
        super().__init__()
        self.scale = nn.Linear(condition_dim, input_dim)
        self.shift = nn.Linear(condition_dim, input_dim)
        
    def forward(self, x, condition):
        scale = self.scale(condition)
        shift = self.shift(condition)
        return x * (1 + scale) + shift

