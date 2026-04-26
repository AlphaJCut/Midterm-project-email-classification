"""Dataset loading helpers: download from Kaggle and merge into one DataFrame."""

import os
import subprocess

import pandas as pd

from config import DATA_DIR, KAGGLE_DATASET_1, KAGGLE_DATASET_2, LABEL_MAP


def download_kaggle_dataset(slug: str, dest_dir: str) -> bool:
    """Download a Kaggle dataset using the kaggle CLI. Requires kaggle.json."""
    os.makedirs(dest_dir, exist_ok=True)
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-p", dest_dir, "--unzip"],
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"  [OK] Downloaded: {slug}")
        return True
    except FileNotFoundError:
        print("  [WARN] kaggle CLI not found. Install with: pip install kaggle")
        return False
    except subprocess.CalledProcessError as e:
        print(f"  [WARN] Kaggle download failed: {e.stderr.strip()}")
        return False


def load_single_dataset(dataset_cfg: dict, data_dir: str) -> pd.DataFrame:
    """Load one dataset and normalise to columns: text (str), label (int 0/1)."""
    filepath = os.path.join(data_dir, dataset_cfg["filename"])

    if not os.path.isfile(filepath):
        print(f"  File not found: {filepath}")
        print(f"  Downloading: {dataset_cfg['slug']}...")
        download_kaggle_dataset(dataset_cfg["slug"], data_dir)

    # Some Kaggle archives unzip into a subdirectory.
    if not os.path.isfile(filepath):
        for root, _, files in os.walk(data_dir):
            for f in files:
                if f == dataset_cfg["filename"]:
                    filepath = os.path.join(root, f)
                    break

    if not os.path.isfile(filepath):
        print(f"  [ERROR] Cannot find {dataset_cfg['filename']}")
        return pd.DataFrame(columns=["text", "label"])

    # Try several encodings — Kaggle CSVs are inconsistent.
    df = None
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            break
        except (UnicodeDecodeError, Exception):
            continue
    if df is None:
        print(f"  [ERROR] Cannot read {filepath}")
        return pd.DataFrame(columns=["text", "label"])

    text_col = dataset_cfg["text_col"]
    label_col = dataset_cfg["label_col"]
    if text_col not in df.columns or label_col not in df.columns:
        print(f"  [ERROR] Expected [{text_col}, {label_col}], found {list(df.columns)}")
        return pd.DataFrame(columns=["text", "label"])

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str)
    out["label"] = pd.to_numeric(df[label_col], errors="coerce")
    out = out.dropna(subset=["text", "label"])
    out["label"] = out["label"].astype(int)
    out = out[out["label"].isin([0, 1])].reset_index(drop=True)

    print(f"  [OK] Loaded {len(out)} rows from {os.path.basename(filepath)}")
    return out


def load_all_datasets(return_sources: bool = False):
    """Load both datasets, tag with source, drop duplicates by text."""
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("LOADING DATASETS FROM KAGGLE")
    print("=" * 60)

    print(f"\n[1] {KAGGLE_DATASET_1['slug']}")
    df1 = load_single_dataset(KAGGLE_DATASET_1, DATA_DIR)
    df1["source"] = "purusinghvi"

    print(f"\n[2] {KAGGLE_DATASET_2['slug']}")
    df2 = load_single_dataset(KAGGLE_DATASET_2, DATA_DIR)
    df2["source"] = "spamassassin"

    combined = pd.concat([df1, df2], ignore_index=True)
    if len(combined) == 0:
        print("\n[FATAL] No data loaded. Check Kaggle API credentials.")
        return (combined, df1, df2) if return_sources else combined

    before = len(combined)
    combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)
    removed = before - len(combined)
    if removed:
        print(f"\n  Removed {removed} duplicates")

    print(f"\n{'=' * 60}")
    print(f"TOTAL: {len(combined)} emails")
    print(f"  Ham:  {(combined['label'] == 0).sum()}")
    print(f"  Spam: {(combined['label'] == 1).sum()}")
    print(f"{'=' * 60}\n")

    if return_sources:
        return combined, df1, df2
    return combined


def get_label_name(label_int: int) -> str:
    return LABEL_MAP.get(label_int, f"Unknown({label_int})")
