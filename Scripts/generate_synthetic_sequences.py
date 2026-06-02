import numpy as np
import pandas as pd
import os

out_dir = "Datasets/synthetic_sequences/processed/numpy_arrays"
os.makedirs(out_dir, exist_ok=True)
metadata_path = "Datasets/synthetic_sequences/metadata/dataset_metadata.csv"
os.makedirs(os.path.dirname(metadata_path), exist_ok=True)

labels = ["HELLO", "YES", "NO", "PLEASE", "THANK_YOU"]
records = []

# Generate 50 dummy sequences per label
for label in labels:
    for i in range(50):
        # random sequence length between 10 and 30
        seq_len = np.random.randint(10, 30)
        # random data simulating 21x3 landmarks
        data = np.random.randn(seq_len, 21, 3).astype(np.float32)
        
        # add a small deterministic shift based on label to give the model something to learn
        shift = labels.index(label) * 0.5
        data += shift
        
        file_name = f"{label}_{i:03d}.npy"
        file_path = os.path.join(out_dir, file_name)
        np.save(file_path, data)
        
        records.append({
            "label": label,
            "path": os.path.relpath(file_path, start=os.path.dirname(metadata_path))
        })

df = pd.DataFrame(records)
df.to_csv(metadata_path, index=False)
print(f"Generated {len(records)} synthetic sequences at {out_dir}")
print(f"Metadata saved to {metadata_path}")
