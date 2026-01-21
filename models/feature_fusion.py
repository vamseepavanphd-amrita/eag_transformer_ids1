"""
Local-Global Feature Fusion (LGFF) module for EAG-Transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalGlobalFeatureFusion(nn.Module):
    """
    Local-Global Feature Fusion module that combines local patterns from 
    convolution with global patterns from attention.
    
    Args:
        d_model (int): Model dimension
        kernel_size (int): Kernel size for local convolution
        dropout (float): Dropout rate
    """
    
    def __init__(self, d_model, kernel_size=3, dropout=0.1):
        super(LocalGlobalFeatureFusion, self).__init__()
        
        self.d_model = d_model
        self.kernel_size = kernel_size
        
        # Local feature extraction using 1D convolution
        self.local_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        
        # Fusion weight network
        self.fusion_weight = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, global_features, residual):
        """
        Forward pass of Local-Global Feature Fusion.
        
        Args:
            global_features: Global features from attention (batch, seq_len, d_model)
            residual: Residual connection from previous layer
            
        Returns:
            Fused features of shape (batch, seq_len, d_model)
        """
        # Local feature extraction
        # Transpose for Conv1d: (batch, d_model, seq_len)
        x_transposed = global_features.transpose(1, 2)
        local_features = self.local_conv(x_transposed)
        local_features = F.relu(local_features)
        local_features = local_features.transpose(1, 2)  # Back to (batch, seq_len, d_model)
        
        # Adaptive fusion weight
        concatenated = torch.cat([local_features, global_features], dim=-1)
        alpha = self.fusion_weight(concatenated)
        
        # Weighted fusion
        fused_features = alpha * local_features + (1 - alpha) * global_features
        
        # Residual connection and normalization
        output = self.layer_norm(residual + self.dropout(fused_features))
        
        return output


class FeedForwardNetwork(nn.Module):
    """
    Position-wise Feed-Forward Network with GELU activation.
    
    Args:
        d_model (int): Model dimension
        d_ff (int): Feed-forward dimension
        dropout (float): Dropout rate
    """
    
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super(FeedForwardNetwork, self).__init__()
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        """
        Forward pass of FFN.
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            
        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        residual = x
        
        x = self.linear1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        
        output = self.layer_norm(residual + x)
        
        return output


class AttentionPooling(nn.Module):
    """
    Attention-based pooling mechanism for sequence reduction.
    
    Args:
        d_model (int): Model dimension
    """
    
    def __init__(self, d_model):
        super(AttentionPooling, self).__init__()
        
        self.attention_weights = nn.Linear(d_model, 1)
        
    def forward(self, x):
        """
        Forward pass of attention pooling.
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            
        Returns:
            Pooled tensor (batch, d_model)
        """
        # Compute attention scores
        attention_scores = self.attention_weights(x)  # (batch, seq_len, 1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Weighted sum
        pooled = torch.sum(attention_weights * x, dim=1)  # (batch, d_model)
        
        return pooled, attention_weights


class TransformerEncoderLayer(nn.Module):
    """
    Complete Transformer Encoder Layer with GAU and LGFF.
    
    Args:
        d_model (int): Model dimension
        num_heads (int): Number of attention heads
        d_k (int): Dimension of Q/K/V
        d_ff (int): Feed-forward dimension
        kernel_size (int): Convolution kernel size
        dropout (float): Dropout rate
        use_gated (bool): Whether to use gated attention
    """
    
    def __init__(self, d_model, num_heads=8, d_k=32, d_ff=1024, 
                 kernel_size=3, dropout=0.1, use_gated=True):
        super(TransformerEncoderLayer, self).__init__()
        
        from .gated_attention import GatedAttentionUnit, MultiHeadAttention
        
        # Attention mechanism
        if use_gated:
            self.attention = GatedAttentionUnit(d_model, num_heads, d_k, dropout)
        else:
            self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Local-Global Feature Fusion
        self.lgff = LocalGlobalFeatureFusion(d_model, kernel_size, dropout)
        
        # Feed-Forward Network
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)
        
    def forward(self, x, mask=None):
        """
        Forward pass of encoder layer.
        
        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        residual = x
        
        # Gated Attention
        global_features, attention_weights = self.attention(x, mask)
        
        # Local-Global Feature Fusion
        fused_features = self.lgff(global_features, residual)
        
        # Feed-Forward Network
        output = self.ffn(fused_features)
        
        return output, attention_weights
