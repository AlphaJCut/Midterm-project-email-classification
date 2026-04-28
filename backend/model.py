"""Singleton bọc mô hình Logistic Regression + TF-IDF đã huấn luyện."""

import os
import pickle

import numpy as np

from config import LABEL_MAP, MODEL_PATH, VECTORIZER_PATH
from preprocess import clean_text


class EmailClassifier:
    """Tải artefact mô hình một lần duy nhất và phục vụ dự đoán cho API/UI."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        """Đọc model.pkl và vectorizer.pkl từ đĩa."""
        if self._loaded:
            return
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Không tìm thấy mô hình: {MODEL_PATH}. Chạy 'python backend/train.py' trước."
            )
        if not os.path.isfile(VECTORIZER_PATH):
            raise FileNotFoundError(
                f"Không tìm thấy vectorizer: {VECTORIZER_PATH}. Chạy 'python backend/train.py' trước."
            )

        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)
        with open(VECTORIZER_PATH, "rb") as f:
            self.vectorizer = pickle.load(f)
        self._loaded = True
        print(
            f"[Model] Đã tải LogisticRegression (shape hệ số: {self.model.coef_.shape}) "
            f"| Từ điển: {len(self.vectorizer.vocabulary_)}"
        )

    def predict(self, text: str) -> dict:
        """Phân loại một email, trả về nhãn, độ tin cậy và điểm từng lớp."""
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
        """Phân loại danh sách email, vector hóa toàn bộ một lần cho hiệu quả."""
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

    def explain(self, text: str, top_k: int = 10) -> dict:
        """Phân rã quyết định thành đóng góp từng đặc trưng TF-IDF theo công thức w × x."""
        if not self._loaded:
            self.load()

        cleaned = clean_text(text)
        X = self.vectorizer.transform([cleaned])

        w = self.model.coef_[0]
        b = float(self.model.intercept_[0])

        x_dense = X.toarray()[0]
        contributions = w * x_dense

        nonzero_idx = np.nonzero(contributions)[0]
        feature_names = self.vectorizer.get_feature_names_out()

        items = [
            {
                "feature": str(feature_names[i]),
                "weight": float(w[i]),
                "tfidf": float(x_dense[i]),
                "contribution": float(contributions[i]),
            }
            for i in nonzero_idx
        ]
        items.sort(key=lambda d: d["contribution"], reverse=True)

        top_spam = [d for d in items if d["contribution"] > 0][:top_k]
        # Sắp xếp tăng dần để lấy đúng các giá trị âm lớn nhất về độ lớn
        top_ham = sorted(
            [d for d in items if d["contribution"] < 0],
            key=lambda d: d["contribution"]
        )[:top_k]

        sum_pos = float(sum(d["contribution"] for d in items if d["contribution"] > 0))
        sum_neg = float(sum(d["contribution"] for d in items if d["contribution"] < 0))
        # app.py đã có result["probability"] từ predict() nên không tính lại ở đây

        return {
            "cleaned_text": cleaned,
            "bias": round(b, 4),
            "sum_positive": round(sum_pos, 4),
            "sum_negative": round(sum_neg, 4),
            "top_spam_features": top_spam,
            "top_ham_features": top_ham,
            "n_active_features": int(len(nonzero_idx)),
        }

    @property
    def is_loaded(self) -> bool:
        return self._loaded


classifier = EmailClassifier()