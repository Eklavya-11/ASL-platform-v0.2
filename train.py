import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Configuration
DATASET_PATH = "Datasets/asl_dataset.csv"
MODEL_DIR = "Models"
MODEL_PATH = os.path.join(MODEL_DIR, "asl_classifier.pkl")

def main():
    print("=" * 60)
    print("                ASL MODEL TRAINING SCRIPT (v0.1)           ")
    print("=" * 60)
    
    # 1. Load dataset
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset file not found at '{DATASET_PATH}'.")
        print("Please run 'python Scripts/collect_data.py' first to collect some training data.")
        return
        
    print(f"Loading dataset from: {DATASET_PATH}...")
    try:
        df = pd.read_csv(DATASET_PATH)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return
        
    if df.empty:
        print("Error: The dataset file is empty. Please collect some samples first.")
        return
        
    print(f"Dataset loaded. Total records: {len(df)}")
    
    # Check class distributions
    class_counts = df["label"].value_counts()
    print("\nClass distribution in dataset:")
    for label, count in class_counts.items():
        print(f"  {label}: {count} samples")
        
    # Check minimum required samples
    unique_classes = df["label"].nunique()
    if unique_classes < 2:
        print("\nError: Model training requires at least 2 distinct classes to train.")
        print("Please run data collection for multiple signs (e.g. HELLO and YES) before training.")
        return
        
    min_samples = class_counts.min()
    if min_samples < 5:
        print("\nWarning: Some classes have very few samples (less than 5).")
        print("We recommend collecting at least 30-50 samples per class for reliable accuracy.")
        
    # 2. Prepare Features (X) and Labels (y)
    # Features are all columns except the 'label' column
    X = df.drop(columns=["label"]).values
    y = df["label"].values
    
    # 3. Train/Test Split
    # We use stratify=y to ensure the train/test split has the same class distribution as the full dataset
    print("\nSplitting dataset into train and test sets (80% train, 20% test)...")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        # Fallback if class counts are too low (e.g. 1 sample of a class) to stratify
        print("Warning: Stratified split failed (likely due to single-sample classes). Performing simple split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
    # 4. Train RandomForest Classifier
    print("Training RandomForestClassifier...")
    # 100 decision trees is a great default for low-dimensional tabular datasets
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("Training completed!")
    
    # 5. Evaluate Model
    print("\nEvaluating model on test set...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("-" * 40)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print("-" * 40)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    print("\nConfusion Matrix:")
    labels_order = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    cm_df = pd.DataFrame(cm, index=labels_order, columns=labels_order)
    print(cm_df)
    
    # 6. Save Model
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"\nSaving trained model to: {MODEL_PATH}...")
    try:
        joblib.dump(model, MODEL_PATH)
        print("Model successfully saved!")
        print("You can now launch the FastAPI backend and React frontend to run live predictions.")
    except Exception as e:
        print(f"Failed to save model: {e}")
    print("=" * 60)

if __name__ == "__main__":
    main()
