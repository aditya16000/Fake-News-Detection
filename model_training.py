"""
Fake News Detection - Complete Model Training Pipeline
Ye file main model training, preprocessing, aur evaluation handle karegi
"""

"""
Fake News Detection - Model Training
Train a Logistic Regression model using TF-IDF.
"""

import os
import re
import string
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# File paths
DATASET_PATH = "data/news.csv"
MODEL_DIR = "models"


def clean_text(text):
    """Clean news text before training."""

    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def main():

    print("Loading dataset...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded:", df.shape)
    print("Columns:", list(df.columns))

    # Find label column
    label_col = None

    for col in ["label", "class", "target", "is_fake"]:
        if col in df.columns:
            label_col = col
            break

    if label_col is None:
        raise ValueError("Label column not found in dataset")

    # Find text columns
    text_columns = []

    for col in ["title", "text", "content", "article", "news"]:
        if col in df.columns:
            text_columns.append(col)

    if not text_columns:
        raise ValueError("News text column not found")

    print("Text columns:", text_columns)
    print("Label column:", label_col)

    # Combine title and article text
    df["combined_text"] = df[text_columns].fillna("").astype(str).agg(
        " ".join, axis=1
    )

    df = df.dropna(subset=[label_col])
    df = df.drop_duplicates(subset=["combined_text"])

    # Clean text
    print("Cleaning news text...")
    df["cleaned_text"] = df["combined_text"].apply(clean_text)

    # Convert labels to binary
    labels = df[label_col]

    if labels.dtype == "object":
        labels = labels.astype(str).str.lower().str.strip()

        label_mapping = {
            "fake": 1,
            "false": 1,
            "1": 1,
            "real": 0,
            "true": 0,
            "0": 0
        }

        labels = labels.map(label_mapping)

    df["label"] = labels

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Keep only binary labels
    df = df[df["label"].isin([0, 1])]

    if df["label"].nunique() != 2:
        raise ValueError(
            "Dataset must contain both fake and real news labels"
        )

    X = df["cleaned_text"]
    y = df["label"]

    print("Final dataset:", df.shape)
    print("Label distribution:")
    print(y.value_counts())

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Creating TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Training Logistic Regression...")

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_tfidf, y_train)

    # Evaluate model
    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)

    print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Save model and vectorizer
    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        model,
        os.path.join(MODEL_DIR, "fake_news_model.pkl")
    )

    joblib.dump(
        vectorizer,
        os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    )

    print("\nModel saved successfully!")
    print("models/fake_news_model.pkl")
    print("models/tfidf_vectorizer.pkl")


if __name__ == "__main__":
    main()
