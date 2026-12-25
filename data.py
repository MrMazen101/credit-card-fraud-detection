"""Load the credit card transactions, downloading them the first time."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "data" / "creditcard.csv"
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def load_transactions():
    if not DATA_PATH.is_file():
        print("Downloading the dataset (150 MB)...")
        DATA_PATH.parent.mkdir(exist_ok=True)
        partial = DATA_PATH.with_suffix(".part")
        urlretrieve(DATA_URL, partial)
        partial.rename(DATA_PATH)
    return pd.read_csv(DATA_PATH)


def prepare(transactions):
    """Remove repeated rows, and replace the skewed amount with its logarithm.

    The time column counts seconds since the first transaction, so it says nothing about new ones.
    """
    transactions = transactions.drop_duplicates()
    features = transactions.drop(columns=["Time", "Amount", "Class"]).assign(LogAmount=np.log1p(transactions["Amount"]))
    return features, transactions["Class"], transactions["Amount"]


def split(*columns, target):
    """Hold out 20% for testing, with the same share of fraud in both parts."""
    return train_test_split(*columns, test_size=0.2, stratify=target, random_state=42)
