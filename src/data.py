from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo


def load_data(cfg):
    cache_path = Path(cfg["data"]["cache_path"])
    target = cfg["data"]["target"]

    if cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        dataset = fetch_ucirepo(id=cfg["data"]["id"])
        # Store features and label in one file 
        # so their row order can never drift apart
        df = pd.concat([dataset.data.features, dataset.data.targets[target]], axis=1)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)

    # Drop exact duplicates before any split to block data leakage
    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=target)
    y = df[target]
    return X, y


def make_split(y, cfg):
    # Stratified train/val/test split, saved once and reused by every experiment
    train_ratio, val_ratio, test_ratio = cfg["split"]["ratios"]
    seed = cfg["split"]["seed"]
    save_path = Path(cfg["split"]["save_path"])
    idx = np.arange(len(y))

    idx_trval, idx_test = train_test_split(
        idx, test_size=test_ratio, stratify=y, random_state=seed
    )
    idx_train, idx_val = train_test_split(
        idx_trval,
        test_size=val_ratio / (train_ratio + val_ratio),
        stratify=y.iloc[idx_trval],
        random_state=seed,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path, train=idx_train, val=idx_val, test=idx_test)
    return idx_train, idx_val, idx_test


def load_split(cfg):
    split = np.load(cfg["split"]["save_path"])
    return split["train"], split["val"], split["test"]

def get_split(y, cfg):
    if Path(cfg["split"]["save_path"]).exists():
        return load_split(cfg)
    return make_split(y, cfg)

def subsample(idx_train, y, fraction, seed):
    # Stratified subset of the training indices for the data size experiment
    if fraction >= 1.0:
        return idx_train
    idx_sub, _ = train_test_split(
        idx_train, train_size=fraction, stratify=y.iloc[idx_train], random_state=seed
    )
    return idx_sub