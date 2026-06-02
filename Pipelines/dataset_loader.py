import os
import pandas as pd
import numpy as np
import logging
from typing import Tuple, List
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class DatasetLoader:
    """
    Standardized dataset loader for curated datasets.
    Supports CSV-based metadata mapping to NumPy arrays.
    """
    def __init__(self, dataset_root: str):
        self.dataset_root = dataset_root
        
    def load_from_csv(self, csv_path: str, label_col: str = 'label', path_col: str = 'path') -> Tuple[np.ndarray, np.ndarray]:
        """
        Loads a dataset defined by a CSV file mapping labels to .npy file paths.
        """
        logger.info(f"Loading dataset from {csv_path}")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Dataset CSV not found at {csv_path}")
            
        df = pd.read_csv(csv_path)
        X_list = []
        y_list = []
        
        for idx, row in df.iterrows():
            label = row[label_col]
            rel_path = row[path_col]
            abs_path = os.path.join(self.dataset_root, rel_path)
            
            if os.path.exists(abs_path):
                features = np.load(abs_path)
                X_list.append(features)
                y_list.append(label)
            else:
                logger.warning(f"Data file not found: {abs_path}")
                
        if len(X_list) == 0:
            raise ValueError("No valid data files found based on the CSV mapping.")
            
        # Assuming features could be 1D arrays, we stack them vertically
        X = np.vstack(X_list)
        y = np.array(y_list)
        logger.info(f"Loaded {len(X)} samples across {len(set(y))} classes.")
        
        return X, y

class SequenceDatasetLoader:
    def __init__(self, dataset_root: str):
        self.dataset_root = dataset_root
        
    def load_from_csv(self, csv_path: str, label_col: str = 'label', path_col: str = 'path') -> Tuple[List[np.ndarray], List[str]]:
        """
        Loads sequences of features.
        Returns:
            X_seq (List[np.ndarray]): List of numpy arrays, each of shape (Seq_Len, 21, 3).
            y_seq (List[str]): List of labels.
        """
        logger.info(f"Loading sequence dataset from {csv_path}")
        df = pd.read_csv(csv_path)
        X_seq = []
        y_seq = []
        
        for idx, row in df.iterrows():
            label = row[label_col]
            rel_path = row[path_col]
            abs_path = os.path.join(self.dataset_root, rel_path)
            
            if os.path.exists(abs_path):
                # Expected shape (Seq_Len, 21, 3) or similar
                features = np.load(abs_path)
                X_seq.append(features)
                y_seq.append(label)
            else:
                logger.warning(f"Data file not found: {abs_path}")
                
        return X_seq, y_seq

class SignLanguageSequenceDataset(Dataset):
    """
    PyTorch Dataset for variable-length sign language sequences.
    """
    def __init__(self, sequences: List[np.ndarray], labels: List[int]):
        self.sequences = sequences
        self.labels = labels
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        # Convert numpy array to float32 tensor
        seq_tensor = torch.tensor(self.sequences[idx], dtype=torch.float32)
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        return seq_tensor, label_tensor

def pad_collate_fn(batch):
    """
    Collate function to pad variable length sequences in a batch.
    """
    sequences, labels = zip(*batch)
    
    # Pad sequences: returns (Batch, Max_Seq_Len, 21, 3)
    padded_seqs = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    
    # Create padding mask: True for padded positions
    # sequences[i] shape: (Seq_Len, 21, 3)
    seq_lens = torch.tensor([s.size(0) for s in sequences])
    max_len = padded_seqs.size(1)
    
    # boolean mask (Batch, Max_Seq_Len)
    mask = torch.arange(max_len)[None, :] >= seq_lens[:, None]
    
    labels_tensor = torch.stack(labels)
    
    return padded_seqs, labels_tensor, mask

