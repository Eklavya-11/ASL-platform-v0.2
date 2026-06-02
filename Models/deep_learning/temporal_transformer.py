import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x

class TemporalTransformer(nn.Module):
    """
    A sequence-to-vector Transformer Encoder that models the temporal trajectory
    and motion of a sign language sequence.
    """
    def __init__(self, feature_dim=128, num_heads=8, num_layers=4, hidden_dim=256, dropout=0.1):
        super(TemporalTransformer, self).__init__()
        
        self.feature_dim = feature_dim
        self.pos_encoder = PositionalEncoding(feature_dim)
        
        # batch_first=True makes standard shape (Batch, Seq, Dim)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=feature_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim, 
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # A token to pool the sequence into a single representation (like ViT CLS token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        
    def forward(self, src, src_key_padding_mask=None):
        """
        Args:
            src: Tensor of shape (Batch, Seq_Len, Feature_Dim)
            src_key_padding_mask: Boolean tensor (Batch, Seq_Len) indicating padded frames
        Returns:
            out: Tensor of shape (Batch, Feature_Dim) representing the entire sequence
        """
        batch_size = src.size(0)
        
        # Append CLS token to the beginning of the sequence
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        src = torch.cat((cls_tokens, src), dim=1)
        
        # Update padding mask for the CLS token
        if src_key_padding_mask is not None:
            cls_mask = torch.zeros((batch_size, 1), dtype=torch.bool, device=src.device)
            src_key_padding_mask = torch.cat((cls_mask, src_key_padding_mask), dim=1)
            
        # Add positional encoding
        src = self.pos_encoder(src)
        
        # Pass through Transformer
        output = self.transformer_encoder(src, src_key_padding_mask=src_key_padding_mask)
        
        # Extract the output for the CLS token (index 0 along Seq_Len dimension)
        cls_output = output[:, 0, :]
        
        return cls_output
