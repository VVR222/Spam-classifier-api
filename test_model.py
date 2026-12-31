from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent


def test_model_loading():
    model = joblib.load(BASE_DIR / "spam_model.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")

    assert model is not None
    assert vectorizer is not None


def test_model_prediction():
    model = joblib.load(BASE_DIR / "spam_model.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")

    message = ["Win money now"]

    features = vectorizer.transform(message)
    prediction = model.predict(features)

    assert prediction[0] in [0, 1]
