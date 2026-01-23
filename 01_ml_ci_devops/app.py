import logging
from functools import wraps

from flask import Flask, jsonify, request
from inference_pipeline import InferencePipeline

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize inference pipeline
try:
    pipeline = InferencePipeline()
    logger.info("Inference pipeline loaded successfully")
except Exception as e:
    logger.error(f"Failed to load inference pipeline: {e}")
    pipeline = None


def require_pipeline(f):
    """Decorator to check if pipeline is loaded"""

    @wraps(f)
    def decorated_function(*args, **kwargs):
        if pipeline is None:
            return jsonify({"error": "Model not loaded"}), 503
        return f(*args, **kwargs)

    return decorated_function


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint"""
    status = "healthy" if pipeline is not None else "unhealthy"
    return jsonify({"status": status, "model_loaded": pipeline is not None}), (
        200 if pipeline else 503
    )


@app.route("/predict", methods=["POST"])
@require_pipeline
def predict():
    """
    Prediction endpoint

    Request body:
    {
        "text": "single text"
        OR
        "texts": ["text1", "text2", ...]
    }
    """
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data provided"}), 400

        # Handle single text or batch
        if "text" in data:
            texts = data["text"]
        elif "texts" in data:
            texts = data["texts"]
        else:
            return jsonify({"error": 'Missing "text" or "texts" field'}), 400

        # Perform inference
        results = pipeline.predict(texts)

        return jsonify(results), 200

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/batch_predict", methods=["POST"])
@require_pipeline
def batch_predict():
    """
    Batch prediction endpoint with configurable batch size

    Request body:
    {
        "texts": ["text1", "text2", ...],
        "batch_size": 32  # optional
    }
    """
    try:
        data = request.get_json()

        if not data or "texts" not in data:
            return jsonify({"error": 'Missing "texts" field'}), 400

        texts = data["texts"]
        batch_size = data.get("batch_size", 32)

        if not isinstance(texts, list):
            return jsonify({"error": '"texts" must be a list'}), 400

        # Perform batch inference
        results = pipeline.batch_predict(texts, batch_size=batch_size)

        return jsonify(results), 200

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/model_info", methods=["GET"])
@require_pipeline
def model_info():
    """Get model information"""
    return (
        jsonify(
            {
                "model_path": str(pipeline.model_path),
                "model_type": type(pipeline.model).__name__,
            }
        ),
        200,
    )


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
