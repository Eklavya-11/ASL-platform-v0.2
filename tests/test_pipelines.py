import pytest
import numpy as np
import os
import pandas as pd
from Pipelines.dataset_loader import DatasetLoader

@pytest.fixture
def dummy_dataset_csv(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    
    # Create dummy .npy files
    feat1 = np.random.rand(63)
    feat2 = np.random.rand(63)
    np.save(data_dir / "feat1.npy", feat1)
    np.save(data_dir / "feat2.npy", feat2)
    
    csv_path = tmp_path / "dataset.csv"
    df = pd.DataFrame({
        'label': ['HELLO', 'YES'],
        'path': ['data/feat1.npy', 'data/feat2.npy']
    })
    df.to_csv(csv_path, index=False)
    
    return str(csv_path), str(tmp_path)

def test_dataset_loader(dummy_dataset_csv):
    csv_path, data_root = dummy_dataset_csv
    loader = DatasetLoader(dataset_root=data_root)
    X, y = loader.load_from_csv(csv_path)
    
    assert X.shape == (2, 63)
    assert len(y) == 2
    assert list(y) == ['HELLO', 'YES']
