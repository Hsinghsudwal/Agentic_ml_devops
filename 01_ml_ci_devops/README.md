# ML Pipeline with CI/CD

A complete MLOps application featuring machine learning pipelines, Flask API, and automated CI/CD with GitHub Actions.

## Features

- **Training Pipeline**: Scikit-learn model training with TF-IDF vectorization
- **Inference Pipeline**: Optimized prediction pipeline with batch support
- **Flask API**: REST API for model serving
- **CI/CD**: Comprehensive GitHub Actions pipeline
- **Testing**: Full test coverage with pytest
- **Code Quality**: Automated linting and formatting checks

## Project Structure

```
.
├── generate_data.py        # Sample data
├── train_pipeline.py       # Model training pipeline
├── inference_pipeline.py   # Inference pipeline
├── app.py                  # Flask API application
├── tests/                  # Test suite
│   └── test_app.py
├── models/                 # Trained models (generated)
├── .github/
│   └── workflows/
│       └── ci.yml         # GitHub Actions CI pipeline
├── requirements.txt       # Python dependencies
└── README.md
```

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone <your-repo-url>
cd ml-pipeline-app

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Model

```bash
python train_pipeline.py
```

This creates a `models/` directory with:
- `sentiment_model.pkl`: Trained model
- `metrics.json`: Training metrics

### 3. Run Flask API

```bash
python app.py
```

API available at `http://localhost:5000`

### 4. Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html
```

## API Endpoints

### Health Check
```bash
GET /health
```

### Single Prediction
```bash
POST /predict
Content-Type: application/json

{
  "text": "This product is amazing!"
}
```

### Batch Prediction
```bash
POST /predict
Content-Type: application/json

{
  "texts": ["Great product!", "Terrible experience"]
}
```

### Batch with Custom Batch Size
```bash
POST /batch_predict
Content-Type: application/json

{
  "texts": ["text1", "text2", "text3"],
  "batch_size": 32
}
```

### Model Information
```bash
GET /model_info
```

## Example Usage

```python
import requests

# Single prediction
response = requests.post('http://localhost:5000/predict',
    json={'text': 'This is an excellent product!'})
print(response.json())

# Output:
# {
#   "count": 1,
#   "results": [{
#     "text": "This is an excellent product!",
#     "prediction": 1,
#     "label": "positive",
#     "confidence": 0.95,
#     "probabilities": {
#       "negative": 0.05,
#       "positive": 0.95
#     }
#   }]
# }
```

## CI/CD Pipeline

The GitHub Actions pipeline automatically:

### On Push/PR:
1. **Test** - Runs pytest across Python 3.9, 3.10, 3.11
2. **Lint** - Checks code with flake8, black, isort, pylint
3. **Security** - Scans with safety and bandit
4. **Build** - Trains model and creates artifact

### On Merge:
- **Staging** - Deploys to staging on `develop` branch
- **Production** - Deploys to production on `main` branch

## Code Quality

### Linting
```bash
# Check formatting
black --check .

# Format code
black .

# Check imports
isort --check-only .

# Sort imports
isort .

# Run flake8
flake8 .

# Run pylint
pylint **/*.py
```

### Testing
```bash
# Run specific test file
pytest tests/test_app.py -v

# Run with markers
pytest -m "not slow"

# Generate HTML coverage report
pytest --cov=. --cov-report=html
open htmlcov/index.html
```

## Configuration

### GitHub Actions Secrets

For deployment, configure these secrets in your repository:

- `STAGING_URL`: Staging environment URL
- `PRODUCTION_URL`: Production environment URL
- Add deployment credentials as needed

### Environment Variables

```bash
# Flask configuration
export FLASK_ENV=development
export FLASK_APP=app.py

# Model configuration
export MODEL_PATH=models/sentiment_model.pkl
```

## Development Workflow

1. Create feature branch: `git checkout -b feature/my-feature`
2. Make changes and add tests
3. Run tests locally: `pytest tests/ -v`
4. Run linting: `black . && isort . && flake8 .`
5. Commit and push: `git push origin feature/my-feature`
6. Create pull request
7. CI pipeline runs automatically
8. Merge after approval and passing tests

## Model Training

The training pipeline uses:
- **Vectorization**: TF-IDF with 5000 max features and bigrams
- **Model**: Logistic Regression with 1000 max iterations
- **Data Split**: 80/20 train/test split
- **Metrics**: Accuracy and classification report

To retrain with custom data:

```python
from train_pipeline import ModelTrainer

# Your data
X_train = ["text 1", "text 2", ...]
y_train = [0, 1, ...]

# Train
trainer = ModelTrainer()
trainer.train(X_train, y_train)
trainer.save_model()
```

## Inference Pipeline

Features:
- Single and batch predictions
- Configurable batch sizes
- Probability scores
- Efficient memory usage

```python
from inference_pipeline import InferencePipeline

pipeline = InferencePipeline()
results = pipeline.predict(["Amazing!", "Terrible!"])
```

## Deployment

### Docker (Optional)

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

Build and run:
```bash
docker build -t ml-app .
docker run -p 5000:5000 ml-app
```

## Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

MIT License

## Learn More

### CI/CD Concepts
- **Continuous Integration**: Automated testing on every commit
- **Continuous Deployment**: Automated deployment to staging/production
- **Artifact Management**: Build artifacts stored and versioned
- **Environment Promotion**: Staged rollout from dev → staging → prod

### YAML Pipeline Structure
- **Jobs**: Independent units of work
- **Steps**: Sequential tasks within jobs
- **Matrix**: Test across multiple versions
- **Artifacts**: Store build outputs
- **Environments**: Deployment targets with approvals

### Test Automation
- **Unit Tests**: Test individual components
- **Integration Tests**: Test component interactions
- **Fixtures**: Reusable test setup
- **Coverage**: Measure test completeness
- **Mocking**: Isolate components for testing
