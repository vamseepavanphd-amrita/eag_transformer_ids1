"""
Gated Attention Unit (GAU) for EAG-Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GatedAttentionUnit(nn.Module):
    """
    Gated Attention Unit that combines attention mechanism with gating operations.
    
    Args:
        d_model (int): Model dimension
        num_heads (int): Number of attention heads
        d_k (int): Dimension of query/key/value projections
        dropout (float): Dropout rate
    """
    
    def __init__(self, d_model, num_heads=8, d_k=32, dropout=0.1):
        super(GatedAttentionUnit, self).__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_k
        
        # Query, Key, Value projections
        self.W_q = nn.Linear(d_model, num_heads * d_k)
        self.W_k = nn.Linear(d_model, num_heads * d_k)
        self.W_v = nn.Linear(d_model, num_heads * d_k)
        
        # Gate projection
        self.W_g = nn.Linear(d_model, d_model)
        
        # Output projection
        self.W_o = nn.Linear(num_heads * d_k, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        """
        Forward pass of Gated Attention Unit.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projections for Q, K, V
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attention_output = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.num_heads * self.d_k
        )
        attention_output = self.W_o(attention_output)
        
        # Gating mechanism
        gate = torch.sigmoid(self.W_g(x))
        gated_output = gate * attention_output
        
        # Residual connection and layer normalization
        output = self.layer_norm(x + self.dropout(gated_output))
        
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention (for comparison/ablation).
    """
    
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        attention_output = torch.matmul(attention_weights, V)
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        attention_output = self.W_o(attention_output)
        
        output = self.layer_norm(x + self.dropout(attention_output))
        
        return output, attention_weights
