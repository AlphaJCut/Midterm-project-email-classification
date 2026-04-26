# Email Spam Classification

A spam/ham email classifier built with TF-IDF + Logistic Regression, served through a FastAPI backend and a Streamlit frontend.


## What this project does

Given the raw text of an email, the system returns whether it's spam or ham along with a probability score. The model is trained on ~89,000 emails merged from two public Kaggle corpora (Enron/TREC + SpamAssassin), preprocessed with a standard NLP pipeline, and vectorised with bigram TF-IDF.

The whole thing runs locally: one command trains the model, one command starts the API, one command opens the UI.

## Highlights

- End-to-end ownership: data ingestion → preprocessing → training → REST API → web UI.
- Two heterogeneous datasets merged and deduplicated into a single Knowledge Base before training, so the model isn't biased toward a single source's writing style.
- Clear separation between training (`backend/train.py`) and serving (`backend/main.py`) — artifacts are persisted to disk and loaded once at API startup, no retrain on every request.
- Batch endpoint (up to 1000 emails per call) for realistic throughput, not just a single-prediction demo.

## Tech stack

**Core ML**
- **scikit-learn** — TF-IDF vectoriser + Logistic Regression classifier
- **NLTK** — tokenisation, English stopwords
- **pandas / NumPy** — data wrangling, label normalisation, deduping

**Serving**
- **FastAPI + Uvicorn** — async REST API with auto-generated Swagger docs
- **Streamlit** — interactive frontend for single / batch predictions
- **Pydantic** — request validation, typed responses

**Tooling**
- Python 3.10+
- Kaggle API for reproducible dataset download
- joblib for model persistence

## Project structure

```
email-classification/
├── backend/
│   ├── config.py        Paths, hyperparameters
│   ├── preprocess.py    NLP pipeline
│   ├── utils.py         Kaggle dataset loader
│   ├── model.py         EmailClassifier (singleton)
│   ├── train.py         Training script
│   ├── main.py          FastAPI app
│   └── saved_model/     Trained artifacts (git-ignored)
├── frontend/
│   └── app.py           Streamlit UI
├── data/                Datasets, auto-downloaded (git-ignored)
├── docs/
│   └── report_en.tex    Project report
├── requirements.txt
├── KNOWLEDGE_BASE.md    Notes on data sources
└── README.md
```

## Setup

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate

pip install -r requirements.txt
```

### Kaggle credentials

The training script downloads datasets through the Kaggle API, so you need an API token:

1. Go to https://www.kaggle.com/settings → Create New API Token.
2. Save `kaggle.json` to:
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
   - Linux/macOS: `~/.kaggle/kaggle.json` (then `chmod 600`)

### Manual dataset download (fallback)

If `train.py` fails to auto-download (firewall, proxy, or you don't want to set up the API token in the location above), grab the two datasets by hand and drop them into `data/`:

The `--unzip` flag works on Windows, Linux and macOS, so you don't need a separate `unzip` tool:

```bash
cd data

# Dataset 1: PuruSinghvi Email Spam Classification (~83k emails)
kaggle datasets download -d purusinghvi/email-spam-classification-dataset --unzip

# Dataset 2: SpamAssassin Email Classification (~6k emails)
kaggle datasets download -d ganiyuolalekan/spam-assassin-email-classification-dataset --unzip
```

After download, the `data/` folder must contain these two files (the training script reads them by exact name):

```
data/
├── combined_data.csv     # from dataset 1
└── spam_assassin.csv     # from dataset 2
```

No Kaggle CLI? Download the zips directly from the dataset pages on kaggle.com (links in [KNOWLEDGE_BASE.md](KNOWLEDGE_BASE.md)) and extract them into `data/` the same way.

## Running it

```bash
# Train (only needed once)
python backend/train.py

# Backend
venv\Scripts\activate
uvicorn backend.main:app --reload --port 8000

# Frontend (Open a new terminal)
venv\Scripts\activate
streamlit run frontend/app.py
```

- Swagger docs: http://localhost:8000/docs
- Streamlit UI: http://localhost:8501

## API

| Method | Path | Description |
|--------|------|-------------|
| GET    | `/health` | Health check |
| POST   | `/predict` | Classify a single email |
| POST   | `/predict/batch` | Classify up to 1000 emails at once |
| GET    | `/metrics` | Metrics from the latest training run |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"email": "Congratulations! You won a million dollars!"}'
```

## Pipeline

```
raw email → clean text → TF-IDF vector → LogReg → {label, probability}
```

1. **Clean**: lowercase, strip URLs / emails / HTML / digits / punctuation, tokenise, drop English stopwords (NLTK).
2. **Vectorise**: TF-IDF, `max_features=15000`, `ngram_range=(1,2)`.
3. **Classify**: `LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)`.
4. **Evaluate**: stratified 80/20 split, report accuracy / precision / recall / F1 + confusion matrix.

## Notes

- Datasets aren't committed to the repo (they're large and re-downloadable). Run `train.py` once and the data folder fills itself in.
- See [KNOWLEDGE_BASE.md](KNOWLEDGE_BASE.md) for what's in the two source datasets and how they were merged.
- The full report (with metrics, error analysis, design decisions) is in `docs/report_en.tex`.
