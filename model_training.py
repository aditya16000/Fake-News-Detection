"""Fake News Detection: full NLP, EDA, five-model comparison and evaluation."""
import json, os, re, string, warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve, auc)

warnings.filterwarnings("ignore")
DATASET_PATH, MODEL_DIR = "data/news.csv", "models"
RANDOM_STATE, MAX_FEATURES = 42, 5000

try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def preprocess_text(text):
    """Clean text, remove NLTK English stopwords and apply Porter stemming."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    tokens = re.findall(r"\b[a-z]+\b", text)
    return " ".join(STEMMER.stem(t) for t in tokens if t not in STOP_WORDS)


def find_column(columns, candidates):
    lookup = {str(c).lower().strip(): c for c in columns}
    return next((lookup[c] for c in candidates if c in lookup), None)


def normalize_labels(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    mapping = {"fake": 1, "false": 1, "1": 1, "real": 0, "true": 0, "0": 0}
    return series.astype(str).str.lower().str.strip().map(mapping)


def make_vectorizer():
    return TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2),
                           min_df=5, max_df=0.70, sublinear_tf=True)


def save_eda(df, text_col):
    os.makedirs(MODEL_DIR, exist_ok=True)
    counts = df["label"].value_counts().reindex([0, 1], fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    counts.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].set_xticklabels(["REAL", "FAKE"])
    axes[0].set_title("Real vs Fake News")
    counts.plot(kind="pie", autopct="%1.1f%%", ax=axes[1])
    axes[1].set_ylabel("")
    axes[1].set_title("Label Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "eda_label_distribution.png"), dpi=180)
    plt.close()
    lengths = df[text_col].astype(str).str.split().str.len().clip(upper=1500)
    plt.figure(figsize=(9, 4))
    plt.hist(lengths, bins=50)
    plt.title("News Article Word Count Distribution")
    plt.xlabel("Word count (clipped at 1500)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "eda_text_stats.png"), dpi=180)
    plt.close()


def main():
    if not os.path.isfile(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}. Place news.csv in data/.")
    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH, encoding="utf-8", low_memory=False)
    label_col = find_column(df.columns, ["label", "class", "target", "is_fake", "fake"])
    title_col = find_column(df.columns, ["title"])
    body_col = find_column(df.columns, ["text", "content", "article", "news"])
    text_col = body_col or title_col
    if label_col is None or text_col is None:
        raise ValueError(f"Cannot find text/label columns. CSV columns: {list(df.columns)}")
    if title_col is not None and body_col is not None and title_col != body_col:
        df["combined_text"] = df[[title_col, body_col]].fillna("").astype(str).agg(" ".join, axis=1)
        text_col = "combined_text"
    df = df.dropna(subset=[text_col, label_col]).copy()
    df["label"] = normalize_labels(df[label_col])
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]
    df[text_col] = df[text_col].astype(str)
    df = df.drop_duplicates(subset=[text_col])
    df = df[df[text_col].str.strip().ne("")]
    if df["label"].nunique() != 2:
        raise ValueError("Dataset must contain both classes: 0=REAL, 1=FAKE.")
    print(f"Rows after cleaning: {len(df):,}")
    print("Labels (0=REAL, 1=FAKE):\n", df["label"].value_counts().sort_index())
    save_eda(df, text_col)

    print("Preprocessing: lowercase, URL/HTML/punctuation/number cleanup, stopword removal, stemming...")
    X = df[text_col].apply(preprocess_text)
    y = df["label"]
    valid = X.str.len().gt(0)
    X, y = X[valid], y[valid]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    vectorizer = make_vectorizer()
    print("TF-IDF: 5000 features, unigram + bigram, min_df=5, max_df=0.70, sublinear_tf=True")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Gradient Boosting needs dense features; SVD gives it a memory-safe 100-D representation.
    reducer = TruncatedSVD(n_components=min(100, X_train_tfidf.shape[1] - 1),
                           random_state=RANDOM_STATE)
    X_train_svd = reducer.fit_transform(X_train_tfidf)
    X_test_svd = reducer.transform(X_test_tfidf)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(random_state=RANDOM_STATE), cv=3),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=35,
            min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100,
            learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE),
    }
    use_svd_names = {"Gradient Boosting"}
    results, fitted = {}, {}
    # 3-fold CV on a stratified training subset to keep runtime reasonable on a laptop.
    cv_indices = X_train.sample(n=min(6000, len(X_train)), random_state=RANDOM_STATE).index
    row_positions = [X_train.index.get_loc(i) for i in cv_indices]
    y_cv = y_train.loc[cv_indices]
    X_cv = X_train_tfidf[row_positions]
    X_cv_svd = X_train_svd[row_positions]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    print("\nTraining and evaluating five algorithms...")
    for name, model in models.items():
        use_svd = name in use_svd_names
        train_x = X_train_svd if use_svd else X_train_tfidf
        test_x = X_test_svd if use_svd else X_test_tfidf
        cv_x = X_cv_svd if use_svd else X_cv
        print(f"\n{name}: fitting...")
        model.fit(train_x, y_train)
        pred = model.predict(test_x)
        score_values = (model.predict_proba(test_x)[:, 1] if hasattr(model, "predict_proba")
                        else model.decision_function(test_x))
        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, score_values),
        }
        try:
            metrics["cv_accuracy"] = float(cross_val_score(
                model, cv_x, y_cv, cv=cv, scoring="accuracy", n_jobs=1).mean())
        except Exception as exc:
            print(f"CV unavailable for {name}: {exc}")
            metrics["cv_accuracy"] = float("nan")
        results[name] = metrics
        fitted[name] = (model, pred, score_values)
        print(" | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))

    # Choose highest test F1, then accuracy. Report the actual held-out metrics.
    best_name = max(results, key=lambda n: (results[n]["f1"], results[n]["accuracy"]))
    best_model, best_pred, best_scores = fitted[best_name]
    os.makedirs(MODEL_DIR, exist_ok=True)
    table = pd.DataFrame(results).T
    table.to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric_name in zip(axes.flat, ["accuracy", "precision", "recall", "f1"]):
        table[metric_name].plot(kind="bar", ax=ax)
        ax.set_title(metric_name.replace("_", " ").title())
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "model_comparison.png"), dpi=180)
    plt.close()

    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, f"confusion_matrix_{best_name.replace(' ', '_')}.png"), dpi=180)
    plt.close()
    fpr, tpr, _ = roc_curve(y_test, best_scores)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"{best_name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {best_name}"); plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, f"roc_curve_{best_name.replace(' ', '_')}.png"), dpi=180)
    plt.close()

    joblib.dump(best_model, os.path.join(MODEL_DIR, "fake_news_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    if best_name in use_svd_names:
        joblib.dump(reducer, os.path.join(MODEL_DIR, "feature_reducer.pkl"))
    elif os.path.exists(os.path.join(MODEL_DIR, "feature_reducer.pkl")):
        os.remove(os.path.join(MODEL_DIR, "feature_reducer.pkl"))
    with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "uses_svd": best_name in use_svd_names,
                   "label_map": {"0": "REAL", "1": "FAKE"},
                   "tfidf_max_features": MAX_FEATURES, "ngram_range": [1, 2]}, f, indent=2)
    print(f"\nBest model selected: {best_name}")
    print("\nClassification report:\n", classification_report(
        y_test, best_pred, target_names=["REAL", "FAKE"], zero_division=0))
    print("Saved trained model, TF-IDF, comparison CSV and EDA/evaluation plots under models/.")


if __name__ == "__main__":
    main()
