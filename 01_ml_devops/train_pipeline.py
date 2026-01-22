import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from generate_data import generate_sample_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


class ModelTrainer:
    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.model = None

    def create_pipeline(self):
        """Create scikit-learn pipeline with TF-IDF and Logistic Regression"""
        return Pipeline(
            [
                ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )

    def train(self, X_train, y_train):
        """Train the model"""
        self.model = self.create_pipeline()
        self.model.fit(X_train, y_train)
        return self.model

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        return {"accuracy": accuracy, "report": report}

    def save_model(self, filename="sentiment_model.pkl"):
        """Save trained model to disk"""
        model_path = self.model_dir / filename
        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
        return model_path

    def save_metrics(self, metrics, filename="metrics.json"):
        """Save training metrics"""
        metrics_path = self.model_dir / filename
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        return metrics_path


if __name__ == "__main__":
    # Generate sample data
    # data = 'data/data.csv'
    # df = pd.read_csv(data)
    # print(df.head(3))
    X, y = generate_sample_data(n_samples=1000)
    # print(X)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    print("Training model...")
    trainer = ModelTrainer()
    trainer.train(X_train, y_train)

    # Evaluate
    print("Evaluating model...")
    metrics = trainer.evaluate(X_test, y_test)
    print(f"Accuracy: {metrics['accuracy']:.4f}")

    # Save artifacts
    model_path = trainer.save_model()
    metrics_path = trainer.save_metrics(metrics)

    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
