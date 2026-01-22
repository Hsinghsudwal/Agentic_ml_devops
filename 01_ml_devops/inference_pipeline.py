import pickle
from pathlib import Path
from typing import Dict, List, Union

import numpy as np


class InferencePipeline:
    def __init__(self, model_path="models/sentiment_model.pkl"):
        self.model_path = Path(model_path)
        self.model = None
        self.load_model()
        self.label_map = {
            cls: ("positive" if cls == 1 else "negative") for cls in self.model.classes_
        }

    def load_model(self):
        """Load the trained model from disk"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {self.model_path}")

    def predict(self, texts: Union[str, List[str]]) -> Dict:
        """
        Perform inference on input text(s)

        Args:
            texts: Single text or list of texts

        Returns:
            Dictionary with predictions and probabilities
        """
        if isinstance(texts, str):
            texts = [texts]

        # Get predictions
        predictions = self.model.predict(texts)
        probabilities = self.model.predict_proba(texts)
        classes = self.model.classes_

        # Format results
        results = []
        for i, text in enumerate(texts):
            # Map each class to its probability
            proba_dict = {
                self.label_map[cls]: float(probabilities[i][j])
                for j, cls in enumerate(classes)
            }
            predicted_label = self.label_map[predictions[i]]
            confidence = float(probabilities[i][classes == predictions[i]][0])

            results.append(
                {
                    "text": text,
                    "prediction": int(predictions[i]),
                    "label": predicted_label,
                    "confidence": confidence,
                    "probabilities": proba_dict,
                }
            )

        return {"count": len(results), "results": results}

    def batch_predict(self, texts: List[str], batch_size: int = 32) -> Dict:
        """Perform batch inference with specified batch size"""
        all_results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_results = self.predict(batch)
            all_results.extend(batch_results["results"])

        return {"count": len(all_results), "results": all_results}


if __name__ == "__main__":
    # Test inference pipeline
    pipeline = InferencePipeline()

    test_texts = [
        "This product is amazing and excellent!",
        "Terrible experience, worst purchase ever",
        "It's okay, nothing special",
    ]

    print("\nRunning inference...")
    results = pipeline.predict(test_texts)

    for result in results["results"]:
        print(f"\nText: {result['text']}")
        print(f"Prediction: {result['label']} (confidence: {result['confidence']:.2%})")
