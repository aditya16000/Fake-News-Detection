
"""
Flask Backend for Fake News Detection
"""

from flask import Flask, render_template, request, jsonify
import joblib
import re
import string
import os

app = Flask(__name__)

# Model paths
MODEL_PATH = "models/fake_news_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

# Load trained model and vectorizer
print("Loading model and vectorizer...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError(
        f"Vectorizer not found: {VECTORIZER_PATH}"
    )

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print("Model and vectorizer loaded successfully!")


def preprocess_text(text):
    """
    Text preprocessing.
    Must match model_training.py
    """

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def predict_news(text):
    """
    Predict whether news is fake or real.
    """

    cleaned_text = preprocess_text(text)

    # Convert text into TF-IDF features
    text_vectorized = vectorizer.transform([cleaned_text])

    # Predict label
    prediction = model.predict(text_vectorized)[0]

    # Calculate confidence
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(text_vectorized)[0]
        confidence = float(max(probabilities) * 100)
    else:
        confidence = 0.0

    result = {
        "prediction": "FAKE" if prediction == 1 else "REAL",
        "confidence": round(confidence, 2),
        "label": int(prediction)
    }

    return result


@app.route("/")
def home():
    """Homepage"""

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Prediction endpoint"""

    try:
        data = request.get_json(silent=True) or {}

        news_text = data.get("text", "")

        if not isinstance(news_text, str):
            return jsonify({
                "error": "News text must be a string"
            }), 400

        if len(news_text.strip()) < 10:
            return jsonify({
                "error": "Please enter at least 10 characters"
            }), 400

        result = predict_news(news_text)

        result["text_length"] = len(news_text)
        result["word_count"] = len(news_text.split())

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "error": f"Prediction failed: {str(e)}"
        }), 500


@app.route("/analyze", methods=["POST"])
def analyze():
    """Detailed news analysis endpoint"""

    try:
        data = request.get_json(silent=True) or {}

        news_text = data.get("text", "")

        if not isinstance(news_text, str) or not news_text.strip():
            return jsonify({
                "error": "Please provide news text"
            }), 400

        result = predict_news(news_text)

        cleaned = preprocess_text(news_text)

        text_features = vectorizer.transform([cleaned])

        feature_names = vectorizer.get_feature_names_out()
        feature_array = text_features.toarray()[0]

        top_indices = feature_array.argsort()[-10:][::-1]

        top_features = [
            {
                "word": feature_names[i],
                "score": round(float(feature_array[i]), 4)
            }
            for i in top_indices
            if feature_array[i] > 0
        ]

        analysis = {
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "label": result["label"],

            "statistics": {
                "original_length": len(news_text),
                "cleaned_length": len(cleaned),
                "word_count": len(news_text.split()),
                "cleaned_word_count": len(cleaned.split()),
                "unique_words": len(set(cleaned.split()))
            },

            "top_features": top_features,

            "cleaned_text": (
                cleaned[:500] + "..."
                if len(cleaned) > 500
                else cleaned
            )
        }

        return jsonify(analysis)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/health", methods=["GET"])
def health():
    """Check whether the application is running"""

    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None
    })


if __name__ == "__main__":

    print("\nStarting Fake News Detection Server...")
    print("Open http://127.0.0.1:5000 in your browser")
    print("Press CTRL+C to stop the server\n")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
