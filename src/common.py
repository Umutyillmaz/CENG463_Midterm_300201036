"""Shared utilities for the CENG463 take-home midterm.

Every notebook imports from here so that data loading, cleaning, the fixed
train/validation/test split and the preprocessing pipeline are *identical*
across Questions 1, 2, 4 and 5.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42  # single global random seed used everywhere

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"
for p in (FIG, TAB, DATA / "splits"):
    p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Adult (classification)
# --------------------------------------------------------------------------
ADULT_COLS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]
ADULT_NUM = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
ADULT_CAT = ["workclass", "marital_status", "occupation", "relationship",
             "race", "sex", "native_country"]
ADULT_DROP = ["fnlwgt", "education"]  # sampling weight / redundant with education_num


def load_adult_raw() -> pd.DataFrame:
    """Raw file exactly as distributed ('?' -> NaN, nothing else changed)."""
    return pd.read_csv(DATA / "adult.csv", header=None, names=ADULT_COLS,
                       skipinitialspace=True, na_values="?")


def load_adult() -> tuple[pd.DataFrame, pd.Series]:
    """Cleaned Adult data: exact duplicates removed, problematic columns dropped.

    Only *row-independent* operations happen here (no statistics are learned),
    so doing them before the split cannot leak information.
    Target: 1 if income >50K else 0.
    """
    df = load_adult_raw()
    df = df.drop_duplicates().reset_index(drop=True)
    y = (df["income"] == ">50K").astype(int).rename("y")
    X = df.drop(columns=ADULT_DROP + ["income"])
    return X, y


def adult_split(X, y, seed=SEED):
    """Fixed stratified 60/20/20 train/val/test split.

    Indices are saved to data/splits so every notebook uses the same rows.
    """
    idx = np.arange(len(y))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.40, stratify=y, random_state=seed)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, stratify=y.iloc[idx_tmp],
                                      random_state=seed)
    np.savez(DATA / "splits" / "adult_split.npz", train=idx_tr, val=idx_va, test=idx_te)
    return idx_tr, idx_va, idx_te


def get_adult_splits():
    """Load data and return (X_tr, X_va, X_te, y_tr, y_va, y_te) using saved indices."""
    X, y = load_adult()
    f = DATA / "splits" / "adult_split.npz"
    if f.exists():
        s = np.load(f)
        idx_tr, idx_va, idx_te = s["train"], s["val"], s["test"]
    else:
        idx_tr, idx_va, idx_te = adult_split(X, y)
    pick = lambda i: (X.iloc[i].reset_index(drop=True), y.iloc[i].reset_index(drop=True))
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = pick(idx_tr), pick(idx_va), pick(idx_te)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def make_preprocessor(scale=True, num_cols=ADULT_NUM, cat_cols=ADULT_CAT, dense=False):
    """Leakage-safe preprocessing. Fitted ONLY when the enclosing Pipeline is fitted,
    i.e. on the training data / training fold.

    numeric     : median imputation -> (optional) standardisation
    categorical : most-frequent imputation -> one-hot, unknown categories ignored
                  (all-zero row) and categories seen <10 times in training merged
                  into an 'infrequent' bucket.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                 sparse_output=not dense)),
    ])
    return ColumnTransformer([("num", Pipeline(num_steps), num_cols),
                              ("cat", cat, cat_cols)])


# --------------------------------------------------------------------------
# California Housing (regression)
# --------------------------------------------------------------------------
HOUSING_TARGET = "median_house_value"
HOUSING_CAT = ["ocean_proximity"]


def load_housing() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA / "california_housing.csv")
    df = df.drop_duplicates().reset_index(drop=True)
    y = df[HOUSING_TARGET]
    X = df.drop(columns=HOUSING_TARGET)
    return X, y


def save_table(df: pd.DataFrame, name: str, float_fmt="%.4f", index=True):
    """Write a table as CSV and as a LaTeX fragment for the report."""
    df.to_csv(TAB / f"{name}.csv", index=index)
    df.to_latex(TAB / f"{name}.tex", float_format=float_fmt, index=index, escape=True)
