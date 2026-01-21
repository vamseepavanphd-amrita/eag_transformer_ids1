"""
Enhanced Attention-Gated Transformer (EAG-Transformer) for IoT Intrusion Detection
"""

import torch
import torch.nn as nn
import math

from .gated_attention import GatedAttentionUnit
from .feature_fusion import TransformerEncoderLayer, AttentionPooling


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer.
    
    Args:
        d_model (int): Model dimension
        max_len (int): Maximum sequence length
        dropout (float): Dropout rate
    """
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class EAGTransformer(nn.Module):
    """
    Enhanced Attention-Gated Transformer for IoT Intrusion Detection.
    
    Args:
        input_dim (int): Input feature dimension
        d_model (int): Model dimension
        num_layers (int): Number of transformer layers
        num_heads (int): Number of attention heads
        d_k (int): Dimension of Q/K/V projections
        d_ff (int): Feed-forward dimension
        num_classes (int): Number of output classes
        max_seq_length (int): Maximum sequence length
        kernel_size (int): Convolution kernel size
        dropout (float): Dropout rate
        use_gated (bool): Whether to use gated attention
        use_pooling (bool): Whether to use attention pooling
    """
    
    def __init__(
        self,
        input_dim,
        d_model=256,
        num_layers=6,
        num_heads=8,
        d_k=32,
        d_ff=1024,
        num_classes=8,
        max_seq_length=512,
        kernel_size=3,
        dropout=0.1,
        use_gated=True,
        use_pooling=True
    ):
        super(EAGTransformer, self).__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        self.use_pooling = use_pooling
        
        # Input embedding
        self.input_embedding = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        
        # Transformer encoder layers
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_k=d_k,
                d_ff=d_ff,
                kernel_size=kernel_size,
                dropout=dropout,
                use_gated=use_gated
            )
            for _ in range(num_layers)
        ])
        
        # Pooling mechanism
        if use_pooling:
            self.pooling = AttentionPooling(d_model)
        else:
            self.pooling = None
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, mask=None, return_attention=False):
        """
        Forward pass of EAG-Transformer.
        
        Args:
            x: Input tensor (batch, seq_len, input_dim) or (batch, input_dim)
            mask: Optional attention mask
            return_attention: Whether to return attention weights
            
        Returns:
            logits: Class logits (batch, num_classes)
            attention_weights: List of attention weights if return_attention=True
        """
        # Handle 2D input (batch, input_dim) -> add sequence dimension
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, input_dim)
        
        # Input embedding
        x = self.input_embedding(x)  # (batch, seq_len, d_model)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Pass through encoder layers
        attention_weights_list = []
        for layer in self.encoder_layers:
            x, attention_weights = layer(x, mask)
            if return_attention:
                attention_weights_list.append(attention_weights)
        
        # Pooling
        if self.pooling is not None:
            x, pooling_weights = self.pooling(x)  # (batch, d_model)
            if return_attention:
                attention_weights_list.append(pooling_weights)
        else:
            # Mean pooling
            x = torch.mean(x, dim=1)  # (batch, d_model)
        
        # Classification
        logits = self.classifier(x)  # (batch, num_classes)
        
        if return_attention:
            return logits, attention_weights_list
        
        return logits
    
    def get_num_params(self):
        """Get number of parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_eag_transformer(config):
    """
    Create EAG-Transformer model from configuration.
    
    Args:
        config: Configuration dictionary or object
        
    Returns:
        EAGTransformer model
    """
    model = EAGTransformer(
        input_dim=config.get('input_dim', 46),
        d_model=config.get('d_model', 256),
        num_layers=config.get('num_layers', 6),
        num_heads=config.get('num_heads', 8),
        d_k=config.get('d_k', 32),
        d_ff=config.get('d_ff', 1024),
        num_classes=config.get('num_classes', 8),
        max_seq_length=config.get('max_seq_length', 512),
        kernel_size=config.get('conv_kernel_size', 3),
        dropout=config.get('dropout', 0.1),
        use_gated=config.get('use_gated', True),
        use_pooling=config.get('use_pooling', True)
    )
    
    print(f"Created EAG-Transformer with {model.get_num_params():,} parameters")
    
    return model


# Variant models for ablation studies
def create_standard_transformer(config):
    """Create standard transformer (without gating) for comparison."""
    config_copy = config.copy()
    config_copy['use_gated'] = False
    return create_eag_transformer(config_copy)


def create_transformer_without_pooling(config):
    """Create transformer without attention pooling."""
    config_copy = config.copy()
    config_copy['use_pooling'] = False
    return create_eag_transformer(config_copy)
