"""Training pipeline: download data, fit Logistic Regression, save artefacts."""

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
    """Mirror log lines to both console and a plain-text file."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def log(self, msg):
        # Section headers / dividers / blank lines: keep raw, no timestamp.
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
    """Log-spaced schedule of max_iter values for warm-start fitting."""
    raw = np.logspace(0, np.log10(max_iter), n_steps)
    schedule = sorted(set(int(round(x)) for x in raw))
    if schedule[0] > 1:
        schedule = [1] + schedule
    if schedule[-1] < max_iter:
        schedule.append(max_iter)
    return schedule


def fit_with_loss_tracking(X_train, y_train, logger):
    """Fit LogisticRegression with warm_start so we can record loss vs. iterations."""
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

    pbar = tqdm(iter_schedule, desc="  Training L-BFGS", ncols=90, unit="step")
    for step, n_iter in enumerate(pbar, 1):
        model.max_iter = n_iter
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_train)
        loss = log_loss(y_train, probs, labels=model.classes_)
        loss_history.append(float(loss))
        pbar.set_postfix({"loss": f"{loss:.4f}", "max_iter": n_iter})
        logger.log(
            f"   Step {step:2d}/{len(iter_schedule)} | "
            f"max_iter={n_iter:4d} | Loss: {loss:.4f}"
        )

    return model, loss_history


def _export_knowledge_base(combined: pd.DataFrame, logger: TrainingLogger):
    """Write the merged KB to a CSV that humans can open in Excel."""
    os.makedirs(DATA_DIR, exist_ok=True)
    kb = combined[["text", "label", "source"]].copy()
    kb["label_name"] = kb["label"].map(LABEL_MAP)
    kb.to_csv(KB_PATH, index=False, encoding="utf-8")
    logger.log(f"   KB CSV -> {KB_PATH} ({len(kb)} rows)")


def _plot_loss_curve(loss_history, iter_schedule, save_path):
    """Render the loss-vs-iteration curve on a log-scaled x-axis."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(iter_schedule, loss_history, "r-o", linewidth=2, markersize=5)
    ax.set_xlabel("Training Iterations (log scale)")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss Curve")
    ax.set_xscale("log")
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    logger = TrainingLogger(TRAINING_LOG_PATH)

    logger.log("=" * 60)
    logger.log("  EMAIL SPAM CLASSIFIER -- TRAINING SESSION START")
    logger.log("  Model: LogisticRegression (sklearn)")
    logger.log("=" * 60)

    # 1. Load datasets
    logger.log("\n[1/6] Loading datasets from Kaggle...")
    df, df1, df2 = load_all_datasets(return_sources=True)
    if len(df) == 0:
        logger.log("[FATAL] No data. Exiting.")
        logger.close()
        sys.exit(1)
    logger.log(f"   -> Loaded: {len(df1)} + {len(df2)} = {len(df)} emails (after dedupe)")
    _export_knowledge_base(df, logger)

    # 2. Preprocessing
    logger.log("\n[2/6] NLP Preprocessing (EN: lowercase, remove URL/HTML/stopwords)...")
    tqdm.pandas(desc="  Cleaning", ncols=90)
    df["clean_text"] = df["text"].progress_apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    logger.log(f"   -> After cleaning: {len(df)} samples")

    # 3. Train/test split
    logger.log("\n[3/6] Train/Test split (stratified 80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    logger.log(f"   -> Train: {len(X_train)} | Test: {len(X_test)}")

    # 4. TF-IDF vectorisation
    logger.log(
        f"\n[4/6] TF-IDF Vectorization (max_features={MAX_FEATURES}, ngram={NGRAM_RANGE})..."
    )
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAM_RANGE)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    logger.log(
        f"   -> Vocab size: {len(vectorizer.vocabulary_)} | Shape: {X_train_tfidf.shape}"
    )

    # 5. Fit Logistic Regression with loss tracking
    logger.log(f"\n[5/6] Training LogisticRegression with {SOLVER} solver...")
    logger.log(
        f"   Hyperparameters: C={C_VALUE}, max_iter={MAX_ITER}, "
        f"solver={SOLVER} (multinomial softmax)"
    )
    y_train_arr = y_train.astype(int).values
    y_test_arr = y_test.astype(int).values
    model, loss_history = fit_with_loss_tracking(X_train_tfidf, y_train_arr, logger)
    logger.log(
        f"   -> Training complete. Loss: {loss_history[0]:.4f} -> {loss_history[-1]:.4f}"
    )

    # 6. Evaluation
    logger.log("\n[6/6] Evaluation on test set...")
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

    # Save artefacts
    logger.log("\n[SAVE] Saving artifacts...")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    logger.log(f"   model.pkl      -> {MODEL_PATH}")
    logger.log(f"   vectorizer.pkl -> {VECTORIZER_PATH}")

    # Loss history CSV (human-readable)
    iter_schedule = _make_iter_schedule(MAX_ITER, N_ITER_LOG)
    iter_schedule = iter_schedule[: len(loss_history)]
    pd.DataFrame({
        "step": list(range(1, len(loss_history) + 1)),
        "max_iter": iter_schedule,
        "loss": loss_history,
    }).to_csv(LOSS_HISTORY_PATH, index=False)
    logger.log(f"   loss_history.csv  -> {LOSS_HISTORY_PATH}")

    _plot_loss_curve(loss_history, iter_schedule, LOSS_CURVE_PATH)
    logger.log(f"   loss_curve.png    -> {LOSS_CURVE_PATH}")

    metrics = {
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model_type": "LogisticRegression (sklearn, multinomial softmax)",
        "hyperparameters": {"C": C_VALUE, "max_iter": MAX_ITER, "solver": SOLVER},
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
        "datasets": [
            "purusinghvi/email-spam-classification-dataset",
            "ganiyuolalekan/spam-assassin-email-classification-dataset",
        ],
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.log(f"   metrics.json      -> {METRICS_PATH}")

    logger.log("\n" + "=" * 60)
    logger.log("  TRAINING COMPLETE")
    logger.log("=" * 60)
    logger.close()

    return model, vectorizer, metrics


if __name__ == "__main__":
    train()
