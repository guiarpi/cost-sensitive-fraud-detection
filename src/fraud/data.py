"""Loading the Kaggle credit-card fraud dataset."""

from __future__ import annotations

import os

import pandas as pd

V_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *V_FEATURES, "Amount", "Class"]

# Model inputs. `Time` is deliberately excluded: it is seconds since the first
# transaction, so under a time-ordered split every test value lies outside the
# training range, and under a random split it only lets the model memorise which
# stretch of the 48 hours had more fraud. Neither generalises.
MODEL_FEATURES = [*V_FEATURES, "Amount"]

KAGGLE_DATASET = "mlg-ulb/creditcardfraud"


def dataset_path() -> str:
    """Local path of creditcard.csv, downloading it via kagglehub on first use."""
    import logging
    import warnings

    warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm, pulled in by kagglehub
    import kagglehub

    # kagglehub logs a version-nag on every call; it is noise in notebook outputs
    logging.getLogger("kagglehub").setLevel(logging.ERROR)
    return os.path.join(kagglehub.dataset_download(KAGGLE_DATASET), "creditcard.csv")


def load_creditcard(dedupe: bool = True, csv_path: str | None = None) -> pd.DataFrame:
    """Load the dataset with a stable ``transaction_id``.

    ``transaction_id`` is the 1-based row number in the original CSV and is assigned
    *before* de-duplication, so ids are identical in every notebook and in PostgreSQL.

    The raw file contains 1,081 exact duplicate rows (19 of them fraud). Left in, a
    random split puts copies of the same transaction on both sides — the model is then
    tested on rows it has literally seen. ``dedupe=True`` keeps the first occurrence.
    """
    df = pd.read_csv(csv_path or dataset_path())
    df.insert(0, "transaction_id", range(1, len(df) + 1))
    if dedupe:
        df = df.drop_duplicates(subset=RAW_COLUMNS, keep="first").reset_index(drop=True)
    return df


def duplicate_summary(df: pd.DataFrame) -> dict:
    """Count exact duplicate rows (all raw columns equal) in a raw frame."""
    dup = df.duplicated(subset=RAW_COLUMNS, keep="first")
    return {
        "rows": len(df),
        "duplicate_rows": int(dup.sum()),
        "duplicate_fraud_rows": int((dup & (df["Class"] == 1)).sum()),
    }
