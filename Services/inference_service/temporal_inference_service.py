import torch
import numpy as np
import logging
import os
from collections import deque
from Models.deep_learning.usr_model import UniversalSignRepresentationModel

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

logger = logging.getLogger(__name__)

class TemporalInferenceService:
    """
    Maintains a rolling window of frames and runs the temporal Transformer model
    to predict sign glosses based on motion sequence.
    """
    def __init__(self, model_path="Models/v1_usr_model.pth", max_seq_len=30):
        self.max_seq_len = max_seq_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.frame_buffer = deque(maxlen=max_seq_len)
        self.model = None
        self.ort_session = None
        self.label_map = []
        
        self.load_model(model_path)
        
    def load_model(self, model_path):
        if not os.path.exists(model_path):
            logger.error(f"Model path does not exist: {model_path}")
            return
            
        if model_path.endswith('.onnx'):
            if not HAS_ONNX:
                logger.error("ONNX Runtime is not installed. Cannot load .onnx model.")
                return
            try:
                self.ort_session = ort.InferenceSession(model_path)
                label_path = model_path.replace('.onnx', '_labels.txt')
                if os.path.exists(label_path):
                    with open(label_path, 'r') as f:
                        self.label_map = [line.strip() for line in f.readlines() if line.strip()]
                logger.info(f"Successfully loaded ONNX Temporal Model from {model_path}")
            except Exception as e:
                logger.error(f"Failed to load ONNX Model: {e}")
        else:
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.label_map = checkpoint['label_map']
                num_classes = len(self.label_map)
                
                self.model = UniversalSignRepresentationModel(num_classes=num_classes)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.to(self.device)
                self.model.eval()
                logger.info(f"Successfully loaded PyTorch Temporal Model from {model_path} with {num_classes} classes.")
            except Exception as e:
                logger.error(f"Failed to load PyTorch Temporal Model: {e}")
                self.model = None

    def add_frame_and_predict(self, frame_landmarks):
        """
        Adds a set of 21x3 landmarks to the temporal buffer and predicts.
        Args:
            frame_landmarks: list or numpy array of shape (21, 3)
        Returns:
            dict: {"prediction": "HELLO", "confidence": 0.95}
        """
        if self.model is None and self.ort_session is None:
            return {"error": "Temporal model not loaded"}
            
        # Convert to numpy and add to buffer
        frame_np = np.array(frame_landmarks, dtype=np.float32)
        
        # Verify shape (21, 3)
        if frame_np.shape != (21, 3):
            return {"error": f"Expected landmark shape (21, 3), got {frame_np.shape}"}
            
        self.frame_buffer.append(frame_np)
        
        # We need a minimum number of frames to make a sensible temporal prediction
        # Let's say at least 5 frames
        if len(self.frame_buffer) < 5:
            return {"prediction": "BUFFERING", "confidence": 0.0}
            
        # Create sequence tensor
        # sequence shape: (Seq_Len, 21, 3)
        seq_tensor = torch.tensor(np.array(self.frame_buffer), dtype=torch.float32)
        
        # Add batch dimension: (1, Seq_Len, 21, 3)
        seq_tensor = seq_tensor.unsqueeze(0).to(self.device)
        
        # Forward pass
        if self.ort_session is not None:
            # ONNX Inference
            seq_np = seq_tensor.cpu().numpy()
            mask_np = np.zeros((1, seq_np.shape[1]), dtype=np.bool_)
            ort_inputs = {
                'input_sequence': seq_np,
                'padding_mask': mask_np
            }
            usr_embedding, logits = self.ort_session.run(None, ort_inputs)
            logits_tensor = torch.tensor(logits)
            probs = torch.nn.functional.softmax(logits_tensor, dim=1)
            conf, pred_idx = torch.max(probs, dim=1)
            usr_out = usr_embedding.tolist()
        else:
            # PyTorch Inference
            with torch.no_grad():
                usr_embedding, logits = self.model(seq_tensor)
                probs = torch.nn.functional.softmax(logits, dim=1)
                conf, pred_idx = torch.max(probs, dim=1)
                usr_out = usr_embedding.cpu().numpy().tolist()
                
        conf_val = conf.item()
        pred_class = self.label_map[pred_idx.item()]
        
        return {
            "prediction": pred_class,
            "confidence": conf_val,
            "usr_embedding": usr_out
        }
            
    def clear_buffer(self):
        self.frame_buffer.clear()
