"""Singleton wrapper around the trained Logistic Regression + TF-IDF vectorizer."""

import os
import pickle

import numpy as np

from config import LABEL_MAP, MODEL_PATH, VECTORIZER_PATH
from preprocess import clean_text


class EmailClassifier:
    """Loads model artefacts once and serves predictions to the API/UI."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        """Read model.pkl and vectorizer.pkl from disk."""
        if self._loaded:
            return
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}. Run 'python backend/train.py' first."
            )
        if not os.path.isfile(VECTORIZER_PATH):
            raise FileNotFoundError(
                f"Vectorizer not found: {VECTORIZER_PATH}. Run 'python backend/train.py' first."
            )

        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)
        with open(VECTORIZER_PATH, "rb") as f:
            self.vectorizer = pickle.load(f)
        self._loaded = True
        print(
            f"[Model] Loaded LogisticRegression (coef shape: {self.model.coef_.shape}) "
            f"| Vocab: {len(self.vectorizer.vocabulary_)}"
        )

    def predict(self, text: str) -> dict:
        """Classify a single email and return label, confidence, per-class scores."""
        if not self._loaded:
            self.load()

        cleaned = clean_text(text)
        X = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(X)[0]
        idx = int(np.argmax(probs))
        label_int = int(self.model.classes_[idx])

        details = {
            LABEL_MAP.get(int(cls), f"Class_{cls}"): round(float(probs[i]), 4)
            for i, cls in enumerate(self.model.classes_)
        }
        return {
            "label": LABEL_MAP.get(label_int, f"Unknown({label_int})"),
            "probability": round(float(probs[idx]), 4),
            "details": details,
        }

    def predict_batch(self, texts: list) -> list:
        """Classify a list of emails. Vectorisation is done once for the whole batch."""
        if not self._loaded:
            self.load()

        cleaned = [clean_text(t) for t in texts]
        X = self.vectorizer.transform(cleaned)
        probs = self.model.predict_proba(X)

        results = []
        for i in range(len(texts)):
            idx = int(np.argmax(probs[i]))
            label_int = int(self.model.classes_[idx])
            details = {
                LABEL_MAP.get(int(cls), f"Class_{cls}"): round(float(probs[i, j]), 4)
                for j, cls in enumerate(self.model.classes_)
            }
            results.append({
                "label": LABEL_MAP.get(label_int, f"Unknown({label_int})"),
                "probability": round(float(probs[i, idx]), 4),
                "details": details,
            })
        return results

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# Module-level singleton; importing this object gives every caller the same instance.
classifier = EmailClassifier()
