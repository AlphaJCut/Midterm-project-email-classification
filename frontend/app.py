"""Giao diện Streamlit để phân loại email spam."""

import html
import io
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BACKEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend")
sys.path.insert(0, BACKEND_DIR)

from config import LABEL_MAP, LOSS_CURVE_PATH, METRICS_PATH, TRAINING_LOG_PATH
from model import classifier
from preprocess import clean_text


SAMPLE_EMAILS = {
    "Spam - Trúng thưởng": (
        "Congratulations!!! You have been selected as the winner of our $1,000,000 "
        "lottery prize. Click the link below to claim your reward immediately. "
        "This offer expires in 24 hours. Act now! http://claim-prize-now.com"
    ),
    "Spam - Quảng cáo thuốc": (
        "Buy cheap Viagra and Cialis online! Best prices guaranteed. Free shipping "
        "worldwide. No prescription needed. Order now and save 80% off retail price."
    ),
    "Spam - Lừa đảo tài khoản": (
        "URGENT: Your bank account has been compromised. Click here to verify your "
        "identity and secure your account immediately. Failure to respond within "
        "24 hours will result in permanent suspension."
    ),
    "Ham - Email công việc": (
        "Hi team, just a reminder that the quarterly review meeting is scheduled for "
        "Thursday at 2pm in Conference Room B. Please prepare your department updates."
    ),
    "Ham - Email cá nhân": (
        "Hey, are we still on for dinner tonight? I was thinking we could try that new "
        "Italian restaurant downtown. Sarah and Mike said they can join us around 7pm."
    ),
    "Ham - Thông báo dự án": (
        "Dear colleagues, the client has approved our proposal and we can proceed with "
        "phase two starting next Monday. Please review the attached timeline."
    ),
}

# Tên cột có thể chứa nội dung email và nhãn trong file CSV tải lên
TEXT_COL_CANDIDATES = [
    "text", "email", "message", "body", "content",
    "email_text", "Email Text", "v2", "Message",
]
LABEL_COL_CANDIDATES = [
    "target", "Target", "label", "Label",
    "spam", "Spam", "class", "Class",
]


st.set_page_config(
    page_title="Phân loại Email - Log-Linear Model",
    layout="wide",
)


@st.cache_resource
def load_model():
    """Tải mô hình một lần và cache lại, trả về True nếu thành công."""
    try:
        classifier.load()
        return True
    except FileNotFoundError:
        return False


def plot_confusion_matrix(cm, classes, title="Ma trận nhầm lẫn"):
    """Vẽ heatmap confusion matrix và trả về buffer ảnh PNG."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(title)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def plot_feature_contributions(top_spam, top_ham):
    """Vẽ biểu đồ thanh ngang gộp đóng góp Spam (đỏ) và Ham (xanh), trả về buffer PNG."""
    items = list(reversed(top_ham)) + list(reversed(top_spam))
    labels = [d["feature"] for d in items]
    values = [d["contribution"] for d in items]
    colors = ["#27ae60" if v < 0 else "#e74c3c" for v in values]

    fig, ax = plt.subplots(figsize=(8, max(3, len(items) * 0.38)))
    bars = ax.barh(labels, values, color=colors, height=0.6)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Đóng góp = w × tfidf")
    ax.set_title("Feature Contribution  |  Đỏ = Spam (+)   Xanh = Ham (−)", fontsize=11)
    for bar, val in zip(bars, values):
        ax.text(
            val + (0.005 if val >= 0 else -0.005),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
        )
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def render_highlighted_text(original_text: str, top_spam, top_ham) -> str:
    """Tô màu từng từ trong email gốc theo đóng góp: đỏ = Spam, xanh = Ham."""
    token_contrib = {}
    for d in top_spam + top_ham:
        feat = d["feature"]
        if " " in feat:
            # Bỏ qua bigram vì không tô màu inline được
            continue
        token_contrib[feat] = d["contribution"]

    if not token_contrib:
        return html.escape(original_text)

    max_abs = max(abs(v) for v in token_contrib.values()) or 1.0

    def color_for(contribution: float) -> str:
        """Tính màu nền tương ứng với độ lớn và chiều đóng góp."""
        intensity = min(abs(contribution) / max_abs, 1.0)
        alpha = 0.25 + 0.55 * intensity
        if contribution > 0:
            return f"background-color: rgba(231, 76, 60, {alpha:.2f}); color: #000;"
        else:
            return f"background-color: rgba(39, 174, 96, {alpha:.2f}); color: #000;"

    parts = re.split(r"(\W+)", original_text)
    out = []
    for part in parts:
        token_lower = part.lower()
        if token_lower in token_contrib:
            style = color_for(token_contrib[token_lower])
            tooltip = f"contribution = {token_contrib[token_lower]:+.4f}"
            out.append(
                f'<span style="{style} padding:1px 3px; border-radius:3px;" '
                f'title="{tooltip}">{html.escape(part)}</span>'
            )
        else:
            out.append(html.escape(part))

    body = "".join(out)
    return (
        '<div style="line-height:1.9; font-family:inherit; '
        "padding:12px; border:1px solid #ddd; border-radius:6px; "
        'background:#fafafa;">' + body + "</div>"
    )


def read_csv_robust(uploaded_file):
    """Thử đọc CSV với nhiều encoding khác nhau, ném lỗi nếu không thành công."""
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Không decode được file CSV")


def detect_column(df, candidates):
    """Tìm cột đầu tiên trong danh sách ứng viên có mặt trong DataFrame."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


model_ready = load_model()

st.title("Hệ thống phân loại Email tự động")
st.caption("Log-Linear Model (sklearn LogisticRegression) + TF-IDF + NLP")

if not model_ready:
    st.error(
        "Mô hình chưa được huấn luyện. Chạy `python backend/train.py` trước khi sử dụng."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(
    ["Phân loại Email", "Phân tích hàng loạt", "Thông tin mô hình"]
)


with tab1:
    st.subheader("Nhập nội dung email để phân loại")

    sample_choice = st.selectbox(
        "Chọn email mẫu để thử nhanh",
        options=["-- Tự nhập --"] + list(SAMPLE_EMAILS.keys()),
    )
    default_text = SAMPLE_EMAILS.get(sample_choice, "")

    email_text = st.text_area(
        "Nội dung email",
        value=default_text,
        height=200,
        placeholder="Dán nội dung email vào đây...",
    )

    col1, _ = st.columns([1, 4])
    with col1:
        predict_btn = st.button("Phân loại", type="primary", use_container_width=True)

    if predict_btn and email_text.strip():
        with st.spinner("Đang phân loại..."):
            result = classifier.predict(email_text)
            explanation = classifier.explain(email_text, top_k=10)

        st.divider()
        label = result["label"]

        if "Spam" in label:
            st.error(f"Kết quả: **{label}**")
        else:
            st.success(f"Kết quả: **{label}**")

        st.metric("Độ tin cậy", f"{result['probability']:.1%}")

        with st.expander("Chi tiết xác suất từng lớp"):
            for cls, prob in result["details"].items():
                st.progress(prob, text=f"{cls}: {prob:.1%}")

        with st.expander(
            "🔍 Phân tích đặc trưng đóng góp (TF-IDF Feature Contribution)",
            expanded=True,
        ):
            st.caption(
                "Diễn giải quyết định của Log-Linear Model bằng cách phân rã tuyến tính "
                "score = b + Σ wᵢ·xᵢ. Đỏ = đẩy về Spam, Xanh = đẩy về Ham."
            )

            n_active = explanation["n_active_features"]
            if n_active == 0:
                st.warning(
                    "Email sau khi tiền xử lý không còn token nào trùng với vocabulary "
                    "của model — không có đặc trưng để phân tích."
                )
            else:
                st.markdown("**Phân rã quyết định (Decision Math)**")
                # Dùng result["probability"] từ predict() thay vì tính lại
                m1, m2, m3 = st.columns(3)
                m1.metric("Bias (b)", f"{explanation['bias']:+.4f}")
                m2.metric("Σ đóng góp Spam (+)", f"{explanation['sum_positive']:+.4f}")
                m3.metric("Σ đóng góp Ham (−)", f"{explanation['sum_negative']:+.4f}")
                st.caption(
                    f"P(Spam) = {result['probability']:.4f}"
                    f"  |  Số đặc trưng active: {n_active}"
                )

                st.divider()

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Top đặc trưng đẩy về SPAM (+)**")
                    if explanation["top_spam_features"]:
                        df_spam = pd.DataFrame(explanation["top_spam_features"])
                        df_spam = df_spam[["feature", "weight", "tfidf", "contribution"]]
                        df_spam.columns = ["Đặc trưng", "Trọng số w", "TF-IDF", "Đóng góp"]
                        df_spam = df_spam.round(4)
                        st.dataframe(df_spam, use_container_width=True, hide_index=True)
                    else:
                        st.info("Không có đặc trưng đẩy về Spam.")

                with c2:
                    st.markdown("**Top đặc trưng đẩy về HAM (−)**")
                    if explanation["top_ham_features"]:
                        df_ham = pd.DataFrame(explanation["top_ham_features"])
                        df_ham = df_ham[["feature", "weight", "tfidf", "contribution"]]
                        df_ham.columns = ["Đặc trưng", "Trọng số w", "TF-IDF", "Đóng góp"]
                        df_ham = df_ham.round(4)
                        st.dataframe(df_ham, use_container_width=True, hide_index=True)
                    else:
                        st.info("Không có đặc trưng đẩy về Ham.")

                st.divider()
                st.markdown("**Biểu đồ đóng góp (Top 10 mỗi chiều)**")
                bar_buf = plot_feature_contributions(
                    explanation["top_spam_features"],
                    explanation["top_ham_features"],
                )
                st.image(bar_buf, use_container_width=True)

                st.divider()
                st.markdown("**Email gốc với đặc trưng được tô màu (chỉ unigram)**")
                st.caption(
                    "Hover vào từng từ để xem giá trị đóng góp. Bigram (cụm 2 từ) "
                    "không tô inline được, xem ở bảng phía trên."
                )
                highlighted = render_highlighted_text(
                    email_text,
                    explanation["top_spam_features"],
                    explanation["top_ham_features"],
                )
                st.markdown(highlighted, unsafe_allow_html=True)

        with st.expander("Văn bản sau khi tiền xử lý NLP"):
            st.code(clean_text(email_text))

    elif predict_btn:
        st.warning("Vui lòng nhập nội dung email.")


with tab2:
    st.subheader("Tải lên file CSV để phân loại hàng loạt")
    st.info(
        "File CSV cần có cột chứa nội dung email (text, email, message...). "
        "Nếu có cột nhãn (target/label), hệ thống sẽ tự đánh giá."
    )

    uploaded_file = st.file_uploader("Chọn file CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df = read_csv_robust(uploaded_file)
        except Exception as e:
            st.error(f"Lỗi khi đọc file: {e}")
            df = None

        if df is not None:
            text_col = detect_column(df, TEXT_COL_CANDIDATES)
            if text_col is None:
                # Fallback: lấy cột kiểu object đầu tiên nếu không khớp tên chuẩn
                obj_cols = df.select_dtypes(include=["object"]).columns
                text_col = obj_cols[0] if len(obj_cols) > 0 else None

            if text_col is None:
                st.error("Không tìm thấy cột chứa nội dung email.")
            else:
                label_col = detect_column(df, LABEL_COL_CANDIDATES)

                st.write(f"Đã tải {len(df)} dòng, {len(df.columns)} cột")
                st.write(f"Cột nội dung email: **{text_col}**")
                if label_col:
                    st.write(f"Cột nhãn thực tế: **{label_col}** (sẽ dùng để đánh giá)")

                preview_cols = [c for c in df.columns if c != label_col]
                st.dataframe(df[preview_cols].head(), use_container_width=True)

                if st.button("Phân loại tất cả", type="primary"):
                    with st.spinner(f"Đang phân loại {len(df)} email..."):
                        results = classifier.predict_batch(
                            df[text_col].astype(str).tolist()
                        )

                    df["Kết quả dự đoán"] = [r["label"] for r in results]
                    df["Độ tin cậy"] = [r["probability"] for r in results]
                    st.success(f"Đã phân loại xong {len(df)} email.")

                    st.divider()
                    st.subheader("Thống kê kết quả")

                    label_counts = df["Kết quả dự đoán"].value_counts()

                    col_a, col_b = st.columns(2)
                    with col_a:
                        fig, ax = plt.subplots(figsize=(5, 3.5))
                        colors = [
                            "#2ecc71" if "Ham" in l else "#e74c3c"
                            for l in label_counts.index
                        ]
                        ax.barh(label_counts.index, label_counts.values, color=colors)
                        ax.set_xlabel("Số lượng email")
                        ax.set_title("Phân bố kết quả")
                        for i, v in enumerate(label_counts.values):
                            ax.text(v + 0.3, i, str(v), va="center")
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                    with col_b:
                        st.dataframe(
                            label_counts.reset_index().rename(
                                columns={"Kết quả dự đoán": "Nhãn", "count": "Số lượng"}
                            ),
                            use_container_width=True,
                        )
                        st.metric(
                            "Độ tin cậy trung bình", f"{df['Độ tin cậy'].mean():.1%}"
                        )

                    if label_col is not None:
                        from sklearn.metrics import (
                            accuracy_score,
                            confusion_matrix,
                            f1_score,
                            precision_score,
                            recall_score,
                        )

                        st.divider()
                        st.subheader("Đánh giá trên dữ liệu đã tải lên")

                        true_labels = df[label_col].copy()
                        if true_labels.dtype in ["int64", "float64"]:
                            # Chuyển nhãn số thành chuỗi theo LABEL_MAP
                            true_labels = true_labels.map(LABEL_MAP).fillna(
                                true_labels.astype(str)
                            )
                        else:
                            true_labels = true_labels.astype(str)

                        pred_labels = df["Kết quả dự đoán"]
                        all_labels = sorted(set(true_labels) | set(pred_labels))
                        cm = confusion_matrix(
                            true_labels, pred_labels, labels=all_labels
                        )

                        cm_buf = plot_confusion_matrix(cm, all_labels)
                        st.image(cm_buf, use_container_width=False)
                        cm_buf.seek(0)
                        st.download_button(
                            "Tải Confusion Matrix (PNG)",
                            data=cm_buf,
                            file_name="confusion_matrix.png",
                            mime="image/png",
                        )

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Accuracy", f"{accuracy_score(true_labels, pred_labels):.2%}")
                        m2.metric("Precision", f"{precision_score(true_labels, pred_labels, average='weighted', zero_division=0):.2%}")
                        m3.metric("Recall", f"{recall_score(true_labels, pred_labels, average='weighted', zero_division=0):.2%}")
                        m4.metric("F1-Score", f"{f1_score(true_labels, pred_labels, average='weighted', zero_division=0):.2%}")

                    st.divider()
                    st.subheader("Kết quả chi tiết")
                    display_cols = [c for c in df.columns if c != label_col]
                    st.dataframe(df[display_cols], use_container_width=True)

                    st.download_button(
                        "Tải kết quả phân loại (CSV)",
                        df[display_cols].to_csv(index=False),
                        "ket_qua_phan_loai.csv",
                        "text/csv",
                    )


with tab3:
    st.subheader("Kết quả đánh giá mô hình")

    if not os.path.isfile(METRICS_PATH):
        st.warning("Chưa có kết quả đánh giá. Chạy `python backend/train.py` trước.")
    else:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        c2.metric("Precision", f"{metrics['precision']:.2%}")
        c3.metric("Recall", f"{metrics['recall']:.2%}")
        c4.metric("F1-Score", f"{metrics['f1_score']:.2%}")

        st.divider()

        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Siêu tham số huấn luyện**")
            hp = metrics.get("hyperparameters", {})
            st.write(f"- C (inverse L2 strength): `{hp.get('C')}`")
            st.write(f"- Max iterations: `{hp.get('max_iter')}`")
            st.write(f"- Solver: `{hp.get('solver')}`")
            st.write(
                f"- Initial loss → Final loss: "
                f"`{metrics.get('initial_loss')}` → `{metrics.get('final_loss')}`"
            )

        with col_b:
            st.write("**Thông tin training**")
            st.write(f"- Model type: `{metrics.get('model_type')}`")
            st.write(f"- Trained at: `{metrics.get('trained_at')}`")
            st.write(f"- Train size: {metrics.get('train_size', 'N/A')} mẫu")
            st.write(f"- Test size: {metrics.get('test_size', 'N/A')} mẫu")
            st.write(f"- Vocab size: {metrics.get('tfidf', {}).get('vocab_size', 'N/A')}")

        st.write("**Nguồn dữ liệu (Knowledge Base)**")
        for ds in metrics.get("datasets", []):
            st.write(f"- `{ds}`")

        if os.path.isfile(LOSS_CURVE_PATH):
            st.divider()
            st.subheader("Đường cong huấn luyện")
            st.image(LOSS_CURVE_PATH, use_container_width=True)

        if "confusion_matrix" in metrics:
            st.divider()
            st.subheader("Ma trận nhầm lẫn (tập kiểm tra)")
            cm = np.array(metrics["confusion_matrix"])
            classes = metrics.get("classes", ["Ham (Not Spam)", "Spam"])
            cm_buf = plot_confusion_matrix(
                cm, classes, "Ma trận nhầm lẫn - Tập kiểm tra"
            )
            st.image(cm_buf, use_container_width=False)
            cm_buf.seek(0)
            st.download_button(
                "Tải Confusion Matrix (PNG)",
                data=cm_buf,
                file_name="confusion_matrix_training.png",
                mime="image/png",
            )

        if os.path.isfile(TRAINING_LOG_PATH):
            with st.expander("Xem training log đầy đủ"):
                with open(TRAINING_LOG_PATH, "r", encoding="utf-8") as f:
                    st.code(f.read(), language="text")

    st.divider()
    st.subheader("Mô tả hệ thống")
    st.markdown(r"""
Pipeline: tiền xử lý NLP → trích xuất TF-IDF → Logistic Regression → softmax.

**Tiền xử lý NLP:** lowercase, xóa URL/email/HTML/số/dấu câu, tách từ, loại stopwords tiếng Anh (NLTK).

**Trích xuất đặc trưng:** TF-IDF với n-grams (1,2), `max_features=15000`.

**Log-Linear Model = Multinomial Logistic Regression:**

$$P(y=k|x) = \frac{\exp(w_k \cdot x + b_k)}{\sum_j \exp(w_j \cdot x + b_j)}$$

Loss = Cross-Entropy + L2 Regularization (`C = 1/λ`). Solver: L-BFGS. Implementation: `sklearn.linear_model.LogisticRegression`.

**Knowledge Base:** 2 dataset Kaggle (PuruSinghvi và SpamAssassin) merge thành `data/knowledge_base.csv`. Chi tiết xem `KNOWLEDGE_BASE.md`.

**Artifacts sau training:** `model.pkl`, `vectorizer.pkl`, `training_log.txt`, `loss_history.csv`, `loss_curve.png`, `metrics.json`.
    """)