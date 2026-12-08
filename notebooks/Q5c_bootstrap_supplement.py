# %% [markdown]
# # Q5(c) supplement – paired bootstrap including Decision Tree vs Gradient Boosting
# Added after review: the third pair in Q5 (RandomForest − GradBoost) was only the mirror of the
# first pair. This notebook replaces it with DecisionTree − GradBoost, the comparison that matters
# for the final selection. It uses ONLY the validation split and the frozen models saved by Q2/Q4;
# the test split is not loaded or evaluated here.

# %%
import sys, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.metrics import f1_score
from src.common import *

_, X_va, _, _, y_va, _ = get_adult_splits()
MODELS = ROOT / "results" / "models"
files = {"LogReg": "q2_LogReg.joblib", "RandomForest": "q4_RandomForest.joblib",
         "DecisionTree": "q4_DecisionTree.joblib", "GradBoost": "q4_GradBoost.joblib"}
pred = {n: joblib.load(MODELS / f).predict(X_va) for n, f in files.items()}
yv = y_va.values
B = 2000

def paired_bootstrap(a, b, seed=SEED):
    rng = np.random.RandomState(seed); n = len(yv); d = np.empty(B)
    for i in range(B):
        idx = rng.randint(0, n, n)
        d[i] = f1_score(yv[idx], pred[a][idx], average="macro") - f1_score(yv[idx], pred[b][idx], average="macro")
    obs = f1_score(yv, pred[a], average="macro") - f1_score(yv, pred[b], average="macro")
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"A": a, "B": b, "observed diff (A−B)": obs, "CI low": lo, "CI high": hi,
            "P(diff≤0) in bootstrap": (d <= 0).mean(), "resamples": B, "unit": "validation row"}

tab = pd.DataFrame([paired_bootstrap("GradBoost", "RandomForest"),
                    paired_bootstrap("GradBoost", "LogReg"),
                    paired_bootstrap("DecisionTree", "GradBoost")])
save_table(tab, "q5_paired_bootstrap_final", index=False)
tab.round(4)
