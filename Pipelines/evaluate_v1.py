import os
import sys
import torch
import numpy as np
import pandas as pd
import time
import argparse
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Models.deep_learning.usr_model import UniversalSignRepresentationModel
from Pipelines.dataset_loader import SequenceDatasetLoader, SignLanguageSequenceDataset, pad_collate_fn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

def evaluate_model(model_path, csv_path, data_root, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
        
    checkpoint = torch.load(model_path, map_location=device)
    unique_labels = checkpoint['label_map']
    num_classes = len(unique_labels)
    
    model = UniversalSignRepresentationModel(num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Load dataset
    loader = SequenceDatasetLoader(dataset_root=data_root)
    try:
        X_seq, y_labels = loader.load_from_csv(csv_path)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    y_idx = [label_to_idx.get(lbl, -1) for lbl in y_labels]
    
    # Use the same split logic (we only care about testing on val)
    _, X_val, _, y_val = train_test_split(X_seq, y_idx, test_size=0.2, random_state=42, stratify=y_idx)
    
    val_dataset = SignLanguageSequenceDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn)
    
    all_preds = []
    all_targets = []
    
    # Latency tracking
    latencies = []
    
    with torch.no_grad():
        for batch_seqs, batch_labels, mask in val_loader:
            batch_seqs = batch_seqs.to(device)
            mask = mask.to(device)
            
            start_time = time.perf_counter()
            _, logits = model(batch_seqs, padding_mask=mask)
            
            # Ensure synchronization if using CUDA/MPS for accurate timing
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elif device.type == 'mps':
                torch.mps.synchronize()
                
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) / batch_seqs.size(0)) # per-sample latency
            
            _, predicted = torch.max(logits.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(batch_labels.numpy())
            
    avg_latency_ms = np.mean(latencies) * 1000
    print("="*50)
    print("              EVALUATION REPORT               ")
    print("="*50)
    print(f"Average Inference Latency: {avg_latency_ms:.2f} ms per sample")
    if avg_latency_ms < 50:
        print("Latency Status: REAL-TIME CAPABLE (< 50ms)")
    else:
        print("Latency Status: TOO SLOW FOR 20Hz INFERENCE")
    print("-"*50)
    print("Classification Report:")
    print(classification_report(all_targets, all_preds, target_names=unique_labels))
    
    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=unique_labels, yticklabels=unique_labels, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - USR v1')
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/confusion_matrix.png')
    print("Saved confusion matrix to reports/confusion_matrix.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Models/v1_usr_model.pth")
    parser.add_argument("--csv", type=str, required=True, help="Dataset CSV")
    parser.add_argument("--data_root", type=str, default=".", help="Data root dir")
    args = parser.parse_args()
    
    evaluate_model(args.model, args.csv, args.data_root)
