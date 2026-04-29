"""Pipeline huấn luyện: tải dữ liệu, fit Logistic Regression, lưu các artefact."""

import datetime
import json
import os
import pickle
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    C_VALUE,
    DATA_DIR,
    KB_PATH,
    LABEL_MAP,
    LOSS_CURVE_PATH,
    LOSS_HISTORY_PATH,
    MAX_FEATURES,
    MAX_ITER,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    NGRAM_RANGE,
    N_ITER_LOG,
    RANDOM_STATE,
    SOLVER,
    TEST_SIZE,
    TRAINING_LOG_PATH,
    VECTORIZER_PATH,
)
from preprocess import clean_text
from utils import load_all_datasets


class TrainingLogger:
    """Ghi log ra cả console lẫn file văn bản thuần túy."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def log(self, msg):
        # Tiêu đề section / đường kẻ / dòng trống: giữ nguyên, không thêm timestamp.
        stripped = msg.strip()
        is_section = stripped.startswith(
            ("[1/", "[2/", "[3/", "[4/", "[5/", "[6/", "===", "[")
        )
        if not stripped or is_section:
            line = msg
        else:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            line = f"  {ts}  {msg}"

        tqdm.write(line)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _make_iter_schedule(max_iter, n_steps):
    """Tạo lịch max_iter log-spaced để dùng với warm-start fitting."""
    raw = np.logspace(0, np.log10(max_iter), n_steps)
    schedule = sorted(set(int(round(x)) for x in raw))
    if schedule[0] > 1:
        schedule = [1] + schedule
    if schedule[-1] < max_iter:
        schedule.append(max_iter)
    return schedule


def fit_with_loss_tracking(X_train, y_train, logger):
    """Fit LogisticRegression với warm_start để ghi lại loss theo từng bước iteration."""
    iter_schedule = _make_iter_schedule(MAX_ITER, N_ITER_LOG)

    model = LogisticRegression(
        C=C_VALUE,
        solver=SOLVER,
        max_iter=iter_schedule[0],
        warm_start=True,
        random_state=RANDOM_STATE,
    )

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    loss_history = []

    pbar = tqdm(iter_schedule, desc="  Đang huấn luyện L-BFGS", ncols=90, unit="bước")
    for step, n_iter in enumerate(pbar, 1):
        model.max_iter = n_iter
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_train)
        loss = log_loss(y_train, probs, labels=model.classes_)
        loss_history.append(float(loss))
        pbar.set_postfix({"loss": f"{loss:.4f}", "max_iter": n_iter})
        logger.log(
            f"   Bước {step:2d}/{len(iter_schedule)} | "
            f"max_iter={n_iter:4d} | Loss: {loss:.4f}"
        )

    return model, loss_history


def _export_knowledge_base(combined: pd.DataFrame, logger: "TrainingLogger"):
    """Ghi KB đã merge ra file CSV để người dùng có thể mở bằng Excel."""
    os.makedirs(DATA_DIR, exist_ok=True)
    kb = combined[["text", "label", "source"]].copy()
    kb["label_name"] = kb["label"].map(LABEL_MAP)
    kb.to_csv(KB_PATH, index=False, encoding="utf-8")
    logger.log(f"   KB CSV -> {KB_PATH} ({len(kb)} dòng)")


def _plot_loss_curve(loss_history, iter_schedule, save_path):
    """Vẽ đồ thị loss theo số iteration với trục x log-scale."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(iter_schedule, loss_history, "r-o", linewidth=2, markersize=5)
    ax.set_xlabel("Số iteration huấn luyện (thang log)")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Đường cong hàm mất mát huấn luyện")
    ax.set_xscale("log")
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _compute_corpus_stats(X_train, vectorizer, model, logger):
    """
    Tính các thống kê corpus để điền vào báo cáo:
      - Độ dài email (median, mean, min, max) tính theo số token sau khi làm sạch
      - Top 10 bigram/unigram phân biệt spam nhất và ham nhất
        (dựa trên hệ số w của mô hình log-linear)
    """
    logger.log("\n[STATS] Tính thống kê corpus và top features...")

    # --- Độ dài email ---
    lengths = np.array([len(text.split()) for text in X_train])
    median_len = float(np.median(lengths))
    mean_len = float(np.mean(lengths))
    min_len = int(np.min(lengths))
    max_len = int(np.max(lengths))

    logger.log(
        f"   Độ dài email (token): median={median_len:.0f} | "
        f"mean={mean_len:.0f} | min={min_len} | max={max_len}"
    )

    # --- Top discriminative features ---
    feature_names = vectorizer.get_feature_names_out()

    # model.coef_ có shape (1, n_features) với binary classification
    # class 1 = Spam, class 0 = Ham
    if model.coef_.shape[0] == 1:
        # Binary: coef_[0] là log-odds của class dương (Spam)
        coef_spam = model.coef_[0]
        coef_ham = -model.coef_[0]
    else:
        # Multinomial
        coef_spam = model.coef_[1]
        coef_ham = model.coef_[0]

    top_n = 10
    top_spam_idx = np.argsort(coef_spam)[-top_n:][::-1]
    top_ham_idx = np.argsort(coef_ham)[-top_n:][::-1]

    top_spam_tokens = list(feature_names[top_spam_idx])
    top_ham_tokens = list(feature_names[top_ham_idx])

    logger.log(f"   Top {top_n} token SPAM: {top_spam_tokens}")
    logger.log(f"   Top {top_n} token HAM:  {top_ham_tokens}")

    stats = {
        "email_length": {
            "median_tokens": round(median_len, 1),
            "mean_tokens": round(mean_len, 1),
            "min_tokens": min_len,
            "max_tokens": max_len,
        },
        "top_spam_tokens": top_spam_tokens,
        "top_ham_tokens": top_ham_tokens,
    }
    return stats


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    logger = TrainingLogger(TRAINING_LOG_PATH)

    logger.log("=" * 60)
    logger.log("  BỘ PHÂN LOẠI EMAIL SPAM -- BẮT ĐẦU PHIÊN HUẤN LUYỆN")
    logger.log("  Mô hình: LogisticRegression (sklearn)")
    logger.log("=" * 60)

    # 1. Tải dữ liệu
    logger.log("\n[1/6] Đang tải dữ liệu từ Kaggle...")
    df, df1, df2 = load_all_datasets(return_sources=True)
    if len(df) == 0:
        logger.log("[LỖI NGHIÊM TRỌNG] Không có dữ liệu. Dừng chương trình.")
        logger.close()
        sys.exit(1)
    logger.log(
        f"   -> Đã tải: {len(df1)} + {len(df2)} = {len(df)} email (sau khi loại trùng)"
    )
    _export_knowledge_base(df, logger)

    # 2. Tiền xử lý NLP
    logger.log("\n[2/6] Tiền xử lý NLP (chữ thường, loại URL/HTML/stopwords)...")
    tqdm.pandas(desc="  Đang làm sạch", ncols=90)
    df["clean_text"] = df["text"].progress_apply(clean_text)
    # Loại bỏ các email rỗng sau khi làm sạch
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    logger.log(f"   -> Sau khi làm sạch: {len(df)} mẫu")

    # 3. Chia tập train/test theo tỉ lệ phân tầng 80/20
    logger.log("\n[3/6] Chia tập Train/Test (phân tầng 80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    logger.log(f"   -> Train: {len(X_train)} | Test: {len(X_test)}")

    # 4. Vector hóa TF-IDF
    logger.log(
        f"\n[4/6] Vector hóa TF-IDF (max_features={MAX_FEATURES}, ngram={NGRAM_RANGE})..."
    )
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    logger.log(
        f"   -> Kích thước vocabulary: {len(vectorizer.vocabulary_)} | "
        f"Shape ma trận: {X_train_tfidf.shape}"
    )

    # 5. Huấn luyện Logistic Regression với theo dõi loss
    logger.log(f"\n[5/6] Huấn luyện LogisticRegression với solver {SOLVER}...")
    logger.log(
        f"   Siêu tham số: C={C_VALUE}, max_iter={MAX_ITER}, "
        f"solver={SOLVER} (multinomial softmax)"
    )
    y_train_arr = y_train.astype(int).values
    y_test_arr = y_test.astype(int).values
    model, loss_history = fit_with_loss_tracking(X_train_tfidf, y_train_arr, logger)
    logger.log(
        f"   -> Huấn luyện hoàn tất. Loss: {loss_history[0]:.4f} -> {loss_history[-1]:.4f}"
    )

    # 6. Đánh giá trên tập test
    logger.log("\n[6/6] Đánh giá trên tập kiểm thử...")
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test_arr, y_pred)
    prec = precision_score(y_test_arr, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test_arr, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test_arr, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test_arr, y_pred)
    target_names = [LABEL_MAP[int(c)] for c in sorted(np.unique(y_test_arr))]

    logger.log(f"   Accuracy:  {acc:.4f}")
    logger.log(f"   Precision: {prec:.4f}")
    logger.log(f"   Recall:    {rec:.4f}")
    logger.log(f"   F1-score:  {f1:.4f}")
    logger.log(f"   Confusion matrix:\n{cm}")

    # Tính thống kê corpus (độ dài email + top features)
    corpus_stats = _compute_corpus_stats(X_train, vectorizer, model, logger)

    # --- Lưu các artefact ---
    logger.log("\n[LƯU] Đang lưu các artefact...")

    # Lưu model và vectorizer dưới dạng pickle
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    logger.log(f"   model.pkl      -> {MODEL_PATH}")
    logger.log(f"   vectorizer.pkl -> {VECTORIZER_PATH}")

    # Lưu lịch sử loss ra CSV để người dùng có thể xem
    iter_schedule = _make_iter_schedule(MAX_ITER, N_ITER_LOG)
    iter_schedule = iter_schedule[: len(loss_history)]
    pd.DataFrame(
        {
            "buoc": list(range(1, len(loss_history) + 1)),
            "max_iter": iter_schedule,
            "loss": loss_history,
        }
    ).to_csv(LOSS_HISTORY_PATH, index=False)
    logger.log(f"   loss_history.csv  -> {LOSS_HISTORY_PATH}")

    # Vẽ và lưu đồ thị loss curve
    _plot_loss_curve(loss_history, iter_schedule, LOSS_CURVE_PATH)
    logger.log(f"   loss_curve.png    -> {LOSS_CURVE_PATH}")

    # Lưu toàn bộ metrics (bao gồm corpus stats) ra JSON
    metrics = {
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model_type": "LogisticRegression (sklearn, multinomial softmax)",
        "hyperparameters": {
            "C": C_VALUE,
            "max_iter": MAX_ITER,
            "solver": SOLVER,
        },
        "tfidf": {
            "max_features": MAX_FEATURES,
            "ngram_range": list(NGRAM_RANGE),
            "vocab_size": len(vectorizer.vocabulary_),
        },
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "final_loss": round(loss_history[-1], 4),
        "initial_loss": round(loss_history[0], 4),
        "classes": target_names,
        "confusion_matrix": cm.tolist(),
        # Thống kê corpus: độ dài email và top discriminative tokens
        "corpus_stats": corpus_stats,
        "datasets": [
            "purusinghvi/email-spam-classification-dataset",
            "ganiyuolalekan/spam-assassin-email-classification-dataset",
        ],
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.log(f"   metrics.json      -> {METRICS_PATH}")

    logger.log("\n" + "=" * 60)
    logger.log("  HUẤN LUYỆN HOÀN TẤT")
    logger.log("=" * 60)
    logger.close()

    return model, vectorizer, metrics


if __name__ == "__main__":
    train()
