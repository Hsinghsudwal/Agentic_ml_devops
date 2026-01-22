import numpy as np
import pandas as pd


def generate_sample_data(n_samples=1000):
    """Generate synthetic sentiment data for demo"""
    positive_words = [
        "good",
        "great",
        "excellent",
        "amazing",
        "wonderful",
        "love",
        "best",
    ]
    negative_words = ["bad", "terrible", "awful", "horrible", "worst", "hate", "poor"]

    texts = []
    labels = []

    for _ in range(n_samples // 2):
        # Positive samples
        words = np.random.choice(positive_words, size=np.random.randint(3, 8))
        texts.append(" ".join(words) + " product review")
        labels.append(1)

        # Negative samples
        words = np.random.choice(negative_words, size=np.random.randint(3, 8))
        texts.append(" ".join(words) + " product review")
        labels.append(0)

    return texts, labels


if __name__ == "__main__":
    # Generate sample data
    print("Generating sample data...")
    data = generate_sample_data(n_samples=1000)

    df = pd.DataFrame(data)

    df.to_csv("data/data.csv")
