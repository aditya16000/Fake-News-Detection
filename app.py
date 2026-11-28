"""Flask web application for Fake News Detection."""
import json, os, joblib
from flask import Flask, render_template, request, jsonify
from model_training import preprocess_text

app = Flask(__name__)
MODEL_PATH, VECTORIZER_PATH = "models/fake_news_model.pkl", "models/tfidf_vectorizer.pkl"
META_PATH, REDUCER_PATH = "models/model_metadata.json", "models/feature_reducer.pkl"
if not os.path.isfile(MODEL_PATH) or not os.path.isfile(VECTORIZER_PATH):
    raise FileNotFoundError("Trained model files missing. Run: python model_training.py")
model, vectorizer = joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
metadata = {}
if os.path.isfile(META_PATH):
    with open(META_PATH, encoding="utf-8") as f: metadata = json.load(f)
uses_svd = bool(metadata.get("uses_svd", False))
reducer = joblib.load(REDUCER_PATH) if uses_svd and os.path.isfile(REDUCER_PATH) else None
if uses_svd and reducer is None:
    raise FileNotFoundError("Selected model requires feature_reducer.pkl. Retrain using model_training.py.")


def predict_news(text):
    cleaned = preprocess_text(text)
    features = vectorizer.transform([cleaned])
    if uses_svd: features = reducer.transform(features)
    label = int(model.predict(features)[0])
    if hasattr(model, "predict_proba"):
        confidence = float(max(model.predict_proba(features)[0]) * 100)
    else:
        import math
        margin = abs(float(model.decision_function(features)[0]))
        confidence = 100.0 / (1.0 + math.exp(-min(margin, 30)))
    return {"prediction": "FAKE" if label == 1 else "REAL",
            "confidence": round(confidence, 2), "label": label,
            "model_name": metadata.get("best_model", type(model).__name__)}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")
        if not isinstance(text, str): return jsonify({"error": "News text must be a string"}), 400
        if len(text.strip()) < 10: return jsonify({"error": "Please enter at least 10 characters"}), 400
        result = predict_news(text)
        result.update({"text_length": len(text), "word_count": len(text.split())})
        return jsonify(result)
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json(silent=True) or {}
        text = data.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Please provide news text"}), 400
        result = predict_news(text)
        cleaned = preprocess_text(text)
        vector = vectorizer.transform([cleaned])
        names, values = vectorizer.get_feature_names_out(), vector.toarray()[0]
        indices = values.argsort()[-10:][::-1]
        return jsonify({**result,
            "statistics": {"original_length": len(text), "cleaned_length": len(cleaned),
                "word_count": len(text.split()), "cleaned_word_count": len(cleaned.split()),
                "unique_words": len(set(cleaned.split()))},
            "top_features": [{"word": names[i], "score": round(float(values[i]), 4)}
                             for i in indices if values[i] > 0],
            "cleaned_text": cleaned[:500] + ("..." if len(cleaned) > 500 else "")})
    except Exception as exc:
        app.logger.exception("Analysis failed")
        return jsonify({"error": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None,
        "selected_model": metadata.get("best_model", type(model).__name__)})


if __name__ == "__main__":
    print("Fake News Detection server: http://127.0.0.1:5000")
    print("Selected model:", metadata.get("best_model", type(model).__name__))
    print("Press CTRL+C to stop.")
    app.run(debug=True, host="127.0.0.1", port=5000)
