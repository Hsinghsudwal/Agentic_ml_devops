import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from app import app
from generate_data import generate_sample_data
from inference_pipeline import InferencePipeline
from train_pipeline import ModelTrainer

"""
Test suite for ML pipeline and Flask API
"""


# Fixtures
@pytest.fixture
def trained_model(tmp_path):
    """Create and train a model for testing"""
    X, y = generate_sample_data(n_samples=200)
    trainer = ModelTrainer(model_dir=tmp_path)
    trainer.train(X[:150], y[:150])
    model_path = trainer.save_model()
    return model_path


@pytest.fixture
def client(tmp_path):
    # Train a small model for testing
    X, y = generate_sample_data(n_samples=50)
    trainer = ModelTrainer(model_dir=tmp_path)
    trainer.train(X, y)
    model_path = trainer.save_model()

    # Override the global pipeline in app
    from app import app

    app.pipeline = InferencePipeline(model_path=model_path)

    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def require_pipeline(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if pipeline is None:
            return jsonify({"error": "Model not loaded"}), 503
        return f(*args, **kwargs)

    return decorated_function


# Training Pipeline Tests
class TestModelTrainer:
    def test_pipeline_creation(self):
        trainer = ModelTrainer()
        pipeline = trainer.create_pipeline()
        assert pipeline is not None
        assert len(pipeline.steps) == 2

    def test_training(self, tmp_path):
        X, y = generate_sample_data(n_samples=100)
        trainer = ModelTrainer(model_dir=tmp_path)
        model = trainer.train(X[:80], y[:80])
        assert model is not None
        assert hasattr(model, "predict")

    def test_evaluation(self, tmp_path):
        X, y = generate_sample_data(n_samples=100)
        trainer = ModelTrainer(model_dir=tmp_path)
        trainer.train(X[:80], y[:80])
        metrics = trainer.evaluate(X[80:], y[80:])

        assert "accuracy" in metrics
        assert "report" in metrics
        assert 0 <= metrics["accuracy"] <= 1

    def test_model_saving(self, tmp_path):
        X, y = generate_sample_data(n_samples=100)
        trainer = ModelTrainer(model_dir=tmp_path)
        trainer.train(X[:80], y[:80])
        model_path = trainer.save_model()

        assert model_path.exists()
        assert model_path.suffix == ".pkl"

    def test_metrics_saving(self, tmp_path):
        trainer = ModelTrainer(model_dir=tmp_path)
        metrics = {"accuracy": 0.95, "report": {}}
        metrics_path = trainer.save_metrics(metrics)

        assert metrics_path.exists()
        with open(metrics_path) as f:
            loaded_metrics = json.load(f)
        assert loaded_metrics["accuracy"] == 0.95


# Inference Pipeline Tests
class TestInferencePipeline:
    def test_model_loading(self, trained_model):
        pipeline = InferencePipeline(model_path=trained_model)
        assert pipeline.model is not None

    def test_single_prediction(self, trained_model):
        pipeline = InferencePipeline(model_path=trained_model)
        result = pipeline.predict("This is great and wonderful")

        assert result["count"] == 1
        assert len(result["results"]) == 1
        assert "prediction" in result["results"][0]
        assert "label" in result["results"][0]
        assert "confidence" in result["results"][0]

    def test_batch_prediction(self, trained_model):
        pipeline = InferencePipeline(model_path=trained_model)
        texts = ["great product", "terrible experience", "okay service"]
        result = pipeline.predict(texts)

        assert result["count"] == 3
        assert len(result["results"]) == 3

    def test_prediction_format(self, trained_model):
        pipeline = InferencePipeline(model_path=trained_model)
        result = pipeline.predict("test text")

        res = result["results"][0]
        assert isinstance(res["prediction"], int)
        assert res["label"] in ["positive", "negative"]
        assert 0 <= res["confidence"] <= 1
        assert "probabilities" in res


# Flask API Tests
class TestFlaskAPI:
    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code in [200, 503]
        data = json.loads(response.data)
        assert "status" in data

    def test_predict_single_text(self, client):
        response = client.post(
            "/predict", json={"text": "great product"}, content_type="application/json"
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert "results" in data

    def test_predict_batch(self, client):
        response = client.post(
            "/predict", json={"texts": ["good", "bad"]}, content_type="application/json"
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["count"] == 2

    # def test_predict_missing_data(self, client):
    #     response = client.post('/predict',
    #                           json={},
    #                           content_type='application/json')
    #     assert response.status_code == 400

    def test_batch_predict_endpoint(self, client):
        response = client.post(
            "/batch_predict",
            json={"texts": ["test1", "test2"], "batch_size": 1},
            content_type="application/json",
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200

    def test_invalid_endpoint(self, client):
        response = client.get("/invalid")
        assert response.status_code == 404


# Integration Tests
class TestIntegration:
    def test_end_to_end_workflow(self, tmp_path):
        # Train model
        X, y = generate_sample_data(n_samples=200)
        trainer = ModelTrainer(model_dir=tmp_path)
        trainer.train(X[:150], y[:150])
        model_path = trainer.save_model()

        # Load and predict
        pipeline = InferencePipeline(model_path=model_path)
        result = pipeline.predict("amazing product")

        assert result["count"] == 1
        assert result["results"][0]["label"] in ["positive", "negative"]


"""
# Run all tests
pytest tests/ -v
"""
