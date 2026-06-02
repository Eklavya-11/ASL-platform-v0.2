import torch
import torch.nn as nn
from Models.deep_learning.spatial_encoder import LandmarkSpatialEncoder
from Models.deep_learning.temporal_transformer import TemporalTransformer

class UniversalSignRepresentationModel(nn.Module):
    """
    The end-to-end Version 1.0 Sign Language deep learning architecture.
    Extracts spatial features using a PointNet-like encoder, models motion
    via a Temporal Transformer, and outputs a Universal Sign Representation (USR)
    embedding, along with a classification projection.
    """
    def __init__(self, num_classes, spatial_dim=128, transformer_heads=8, transformer_layers=4):
        super(UniversalSignRepresentationModel, self).__init__()
        
        self.spatial_encoder = LandmarkSpatialEncoder(in_channels=3, out_dim=spatial_dim)
        
        self.temporal_transformer = TemporalTransformer(
            feature_dim=spatial_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers
        )
        
        # Projection Head (Translates USR to Specific Gloss Classes)
        self.classification_head = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(spatial_dim, num_classes)
        )
        
    def forward(self, x, padding_mask=None):
        """
        Args:
            x: Tensor of shape (Batch, Seq_Len, Num_Points, Channels) e.g. (B, T, 21, 3)
            padding_mask: Boolean tensor (Batch, Seq_Len) indicating padded frames
        Returns:
            usr_embedding: (Batch, Feature_Dim) The language-agnostic motion embedding
            logits: (Batch, Num_Classes) The predicted gloss logits
        """
        batch_size, seq_len, num_points, channels = x.size()
        
        # Reshape to process all frames across the batch through the spatial encoder
        # x_flat: (Batch * Seq_Len, Num_Points, Channels)
        x_flat = x.view(batch_size * seq_len, num_points, channels)
        
        # Get spatial embeddings for each frame
        # spatial_feats: (Batch * Seq_Len, spatial_dim)
        spatial_feats = self.spatial_encoder(x_flat)
        
        # Reshape back to sequence
        # spatial_seq: (Batch, Seq_Len, spatial_dim)
        spatial_seq = spatial_feats.view(batch_size, seq_len, -1)
        
        # Pass through temporal transformer to get USR
        # usr_embedding: (Batch, spatial_dim)
        usr_embedding = self.temporal_transformer(spatial_seq, src_key_padding_mask=padding_mask)
        
        # Predict class
        logits = self.classification_head(usr_embedding)
        
        return usr_embedding, logits
