"""Chronological train/validation/test partitions with indivisible time groups."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass
class DataPartitions:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

def chronological_split(df: pd.DataFrame, train_fraction: float=.70, validation_fraction: float=.15) -> DataPartitions:
    if "TransactionDT" not in df:
        raise ValueError("TransactionDT is required for chronological evaluation.")
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Invalid split fractions.")
    timestamps = pd.to_numeric(df["TransactionDT"], errors="coerce")
    if not np.isfinite(timestamps.to_numpy(dtype=float)).all():
        raise ValueError("TransactionDT must contain finite timestamps.")
    ordered = df.assign(TransactionDT=timestamps).sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    a, b = int(n * train_fraction), int(n * (train_fraction + validation_fraction))
    if a < 2 or b <= a or b >= n:
        raise ValueError("Dataset too small for requested partitions.")
    # Move each boundary to the end of its timestamp group. No timestamp is
    # shared between training, validation and held-out test.
    times = ordered["TransactionDT"].to_numpy()
    a = int(np.searchsorted(times, times[a-1], side="right"))
    b = int(np.searchsorted(times, times[b-1], side="right"))
    if b <= a or b >= n:
        raise ValueError("Cannot create three strictly chronological partitions from timestamp groups.")
    parts = DataPartitions(ordered.iloc[:a].copy(), ordered.iloc[a:b].copy(), ordered.iloc[b:].copy())
    if any(p.isFraud.nunique() < 2 for p in (parts.train, parts.validation, parts.test)):
        raise ValueError("Every partition needs both classes.")
    return parts
