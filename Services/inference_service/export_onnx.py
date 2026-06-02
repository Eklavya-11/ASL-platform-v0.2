import os
import sys
import torch
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from Models.deep_learning.usr_model import UniversalSignRepresentationModel

def export_to_onnx(pth_path, onnx_path):
    print("=" * 50)
    print("        ONNX Model Export (Uni-Sign v1)        ")
    print("=" * 50)
    
    if not os.path.exists(pth_path):
        print(f"Error: Could not find PyTorch model at {pth_path}")
        return
        
    print(f"Loading weights from {pth_path}...")
    checkpoint = torch.load(pth_path, map_location='cpu')
    
    unique_labels = checkpoint['label_map']
    num_classes = len(unique_labels)
    
    model = UniversalSignRepresentationModel(num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # We need a dummy input to trace the model architecture
    # Shape: (Batch_Size, Sequence_Length, Num_Points, Coordinates)
    # We will use Batch=1, Seq_Len=30, Points=21, Coords=3
    dummy_input = torch.randn(1, 30, 21, 3, dtype=torch.float32)
    # Padding mask (Batch, Seq_Len) -> all False (not masked)
    dummy_mask = torch.zeros(1, 30, dtype=torch.bool)
    
    print("Tracing model...")
    
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    
    try:
        torch.onnx.export(
            model,
            (dummy_input, dummy_mask),
            onnx_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input_sequence', 'padding_mask'],
            output_names=['usr_embedding', 'logits'],
            dynamic_axes={
                'input_sequence': {0: 'batch_size', 1: 'sequence_length'},
                'padding_mask': {0: 'batch_size', 1: 'sequence_length'},
                'usr_embedding': {0: 'batch_size'},
                'logits': {0: 'batch_size'}
            }
        )
        print(f"Success! ONNX model exported to {onnx_path}")
        
        # Save the label map next to the onnx file for inference
        label_map_path = onnx_path.replace('.onnx', '_labels.txt')
        with open(label_map_path, 'w') as f:
            for lbl in unique_labels:
                f.write(f"{lbl}\n")
        print(f"Saved label map to {label_map_path}")
        
    except Exception as e:
        print(f"Failed to export ONNX model: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pth", default="Models/v1_usr_model.pth")
    parser.add_argument("--onnx", default="Models/v1_usr_model.onnx")
    args = parser.parse_args()
    
    export_to_onnx(args.pth, args.onnx)
