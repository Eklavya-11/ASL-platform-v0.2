import torch
import torch.nn as nn
import torch.nn.functional as F

class LandmarkSpatialEncoder(nn.Module):
    """
    A PointNet-inspired spatial encoder that processes 21x3 hand landmarks.
    It applies an MLP to each point independently, then applies a permutation-invariant
    symmetric function (Max Pooling) to aggregate global spatial context, and finally
    outputs a dense embedding for the frame.
    """
    def __init__(self, in_channels=3, out_dim=128):
        super(LandmarkSpatialEncoder, self).__init__()
        
        # Point-wise MLP (processes each of the 21 points independently)
        self.conv1 = nn.Conv1d(in_channels, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        
        # Batch Normalization
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        
        # Global Feature MLP
        self.fc1 = nn.Linear(256, 256)
        self.bn4 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, out_dim)
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (Batch, Num_Points, Channels), e.g. (B, 21, 3)
        Returns:
            out: Tensor of shape (Batch, out_dim)
        """
        # Conv1d expects (Batch, Channels, Num_Points)
        x = x.transpose(1, 2)
        
        # Point-wise features
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Global aggregation (Max Pool across points)
        # Output shape: (B, 256, 1) -> (B, 256)
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 256)
        
        # Global MLP
        x = F.relu(self.bn4(self.fc1(x)))
        out = self.fc2(x)
        
        return out
