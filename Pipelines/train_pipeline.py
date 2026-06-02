import os
import joblib
import logging
import argparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Pipelines.dataset_loader import DatasetLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Abstracted pipeline for training the ASL recognition model using a dataset-driven approach.
    Currently configured to use RandomForest for MVP backward compatibility, but architected
    to be easily swappable to PointNet or other PyTorch architectures.
    """
    def __init__(self, model_save_path: str = "Models/asl_classifier.pkl"):
        self.model_save_path = model_save_path
        self.model = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
        
    def train(self, X, y):
        logger.info(f"Starting training on {len(X)} samples...")
        
        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Train model
        self.model.fit(X_train, y_train)
        logger.info("Training complete.")
        
        # Evaluate on test set
        predictions = self.model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        logger.info(f"Validation Accuracy: {acc * 100:.2f}%")
        logger.info("\n" + classification_report(y_test, predictions))
        
        # Save model
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        joblib.dump(self.model, self.model_save_path)
        logger.info(f"Model saved to {self.model_save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Uni-Sign model.")
    parser.add_argument("--csv", type=str, required=True, help="Path to the dataset CSV metadata.")
    parser.add_argument("--data_root", type=str, default=".", help="Root directory of the dataset files.")
    parser.add_argument("--out_model", type=str, default="Models/asl_classifier.pkl", help="Output path for the trained model.")
    args = parser.parse_args()
    
    try:
        loader = DatasetLoader(dataset_root=args.data_root)
        X, y = loader.load_from_csv(args.csv)
        
        trainer = ModelTrainer(model_save_path=args.out_model)
        trainer.train(X, y)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
