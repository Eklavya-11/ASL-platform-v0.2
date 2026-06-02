import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import logging
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Models.deep_learning.usr_model import UniversalSignRepresentationModel
from Pipelines.dataset_loader import SequenceDatasetLoader, SignLanguageSequenceDataset, pad_collate_fn

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_model(csv_path, data_root, epochs=50, batch_size=16, lr=1e-4, model_save_path="Models/v1_usr_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Setup TensorBoard
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(log_dir=f"runs/usr_v1_{timestamp}")
    
    # Load dataset
    loader = SequenceDatasetLoader(dataset_root=data_root)
    try:
        X_seq, y_labels = loader.load_from_csv(csv_path)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return

    # Convert labels to indices
    unique_labels = sorted(list(set(y_labels)))
    label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    y_idx = [label_to_idx[lbl] for lbl in y_labels]
    
    logger.info(f"Classes found ({len(unique_labels)}): {unique_labels}")
    
    # Train / Val Split
    X_train, X_val, y_train, y_val = train_test_split(X_seq, y_idx, test_size=0.2, random_state=42, stratify=y_idx)
    
    train_dataset = SignLanguageSequenceDataset(X_train, y_train)
    val_dataset = SignLanguageSequenceDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=pad_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn)
    
    # Initialize Model
    model = UniversalSignRepresentationModel(num_classes=len(unique_labels))
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Mixed Precision Scaler
    scaler = torch.amp.GradScaler(device.type) if device.type in ['cuda', 'mps'] else None
    
    logger.info(f"Starting training for {epochs} epochs...")
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # ---------- TRAINING ----------
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch_seqs, batch_labels, mask in train_pbar:
            batch_seqs = batch_seqs.to(device)
            batch_labels = batch_labels.to(device)
            mask = mask.to(device)
            
            optimizer.zero_grad()
            
            if scaler:
                with torch.amp.autocast(device_type=device.type):
                    usr_embeddings, logits = model(batch_seqs, padding_mask=mask)
                    loss = criterion(logits, batch_labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                usr_embeddings, logits = model(batch_seqs, padding_mask=mask)
                loss = criterion(logits, batch_labels)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            train_total += batch_labels.size(0)
            train_correct += (predicted == batch_labels).sum().item()
            
            train_pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        epoch_train_loss = train_loss / len(train_loader)
        epoch_train_acc = 100 * train_correct / train_total
        
        # ---------- VALIDATION ----------
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_seqs, batch_labels, mask in val_loader:
                batch_seqs = batch_seqs.to(device)
                batch_labels = batch_labels.to(device)
                mask = mask.to(device)
                
                if scaler:
                    with torch.amp.autocast(device_type=device.type):
                        usr_embeddings, logits = model(batch_seqs, padding_mask=mask)
                        loss = criterion(logits, batch_labels)
                else:
                    usr_embeddings, logits = model(batch_seqs, padding_mask=mask)
                    loss = criterion(logits, batch_labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                val_total += batch_labels.size(0)
                val_correct += (predicted == batch_labels).sum().item()
                
        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = 100 * val_correct / val_total
        
        logger.info(f"Epoch {epoch+1} - Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.2f}% | Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.2f}%")
        
        # TensorBoard Logging
        writer.add_scalar('Loss/train', epoch_train_loss, epoch)
        writer.add_scalar('Loss/val', epoch_val_loss, epoch)
        writer.add_scalar('Accuracy/train', epoch_train_acc, epoch)
        writer.add_scalar('Accuracy/val', epoch_val_acc, epoch)
        
        # Checkpointing
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'label_map': unique_labels
            }, model_save_path)
            logger.info(f"--> Saved new best model (Val Loss: {best_val_loss:.4f})")
            
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Dataset CSV")
    parser.add_argument("--data_root", type=str, default=".", help="Data root dir")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out_model", type=str, default="Models/v1_usr_model.pth")
    args = parser.parse_args()
    
    train_model(args.csv, args.data_root, args.epochs, args.batch_size, args.lr, model_save_path=args.out_model)
