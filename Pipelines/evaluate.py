import os
import joblib
import logging
import argparse
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Pipelines.dataset_loader import DatasetLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def evaluate_model(model_path: str, csv_path: str, data_root: str):
    logger.info(f"Evaluating model {model_path} on dataset {csv_path}")
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        return
        
    # Load model
    model = joblib.load(model_path)
    logger.info("Model loaded successfully.")
    
    # Load data
    loader = DatasetLoader(dataset_root=data_root)
    X, y = loader.load_from_csv(csv_path)
    
    # Predict
    logger.info("Running inference...")
    predictions = model.predict(X)
    
    # Metrics
    acc = accuracy_score(y, predictions)
    logger.info(f"Evaluation Accuracy: {acc * 100:.2f}%")
    
    logger.info("\nClassification Report:\n" + classification_report(y, predictions))
    logger.info("\nConfusion Matrix:\n" + str(confusion_matrix(y, predictions)))
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained Uni-Sign model.")
    parser.add_argument("--model", type=str, default="Models/asl_classifier.pkl", help="Path to the trained model.")
    parser.add_argument("--csv", type=str, required=True, help="Path to the test dataset CSV metadata.")
    parser.add_argument("--data_root", type=str, default=".", help="Root directory of the dataset files.")
    args = parser.parse_args()
    
    try:
        evaluate_model(args.model, args.csv, args.data_root)
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
