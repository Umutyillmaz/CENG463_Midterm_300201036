"""Builds compact, readable LaTeX versions of the result tables for the report.

Reads only the CSV/JSON files written by the notebooks (no model is fitted, no split is touched)
and writes them to results/tables/report/. Run from the project root:
    python src/make_report_tables.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
OUT = T / "report"
OUT.mkdir(exist_ok=True)


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("<", r"$<$"), (">", r"$>$"), ("−", "$-$"), ("≤", r"$\le$"), ("±", r"$\pm$")]:
        s = s.replace(a, b)
    return s


def write(df, name, colfmt=None, fmt="{:.3f}", index=True, size="small"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    cols = ([df.index.name or ""] if index else []) + list(df.columns)
    if colfmt is None:
        colfmt = ("l" if index else "") + "r" * len(df.columns)
    lines = [rf"{{\{size}", rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for i, row in df.iterrows():
        vals = ([i] if index else []) + list(row.values)
        lines.append(" & ".join(esc(v) for v in vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ---------------- Q1
a = pd.read_csv(T / "q1_audit_table.csv", index_col=0)
a["range"] = [f"{int(lo)}–{int(hi)}" if t == "numeric" else "" for t, lo, hi in zip(a["type"], a["min"], a["max"])]
a = a.assign(type=a["type"].map({"numeric": "num", "categorical": "cat"}))
a = a[["type", "n_missing", "pct_missing", "n_unique", "range", "rarest_category (count)", "note"]]
a.columns = ["type", "missing", "% miss.", "unique", "range", "rarest category (count)", "note"]
a["% miss."] = a["% miss."].map("{:.2f}".format)
write(a.fillna(""), "q1_audit_table", colfmt="lllrrlp{2.7cm}p{3.5cm}", size="footnotesize")

t = pd.read_csv(T / "q1_transformations_by_model.csv", index_col=0)
write(t, "q1_transformations_by_model", colfmt="p{3cm}p{4cm}p{4.6cm}p{3.6cm}", size="footnotesize")

s = pd.read_csv(T / "q1_stratified_vs_random.csv")
s.columns = ["n", "sampling", "mean dev.", "max dev.", "p95 dev."]
write(s, "q1_stratified_vs_random", fmt="{:.2f}", index=False)

l = pd.read_csv(T / "q1_leakage_demo.csv")
l.columns = ["demo", "procedure", "AUC mean", "AUC std"]
write(l, "q1_leakage_demo", index=False)

# ---------------- Q2
g = json.load(open(T / "q2_best_params.json"))
sp = pd.read_csv(T / "q2_search_spaces.csv", index_col=0)
rows = []
for m, r in sp.iterrows():
    grid = "; ".join(f"{k.split('__')[-1]} $\\in$ {v}" for k, v in r.items() if v != "—")
    rows.append({"model": m, "grid": grid or "none"})
sp = pd.DataFrame(rows)
lines = [r"{\small", r"\begin{tabular}{p{4.6cm}p{11cm}}", r"\toprule", r"model & search space (5-fold CV, Macro-F1) \\", r"\midrule"]
lines += [f"{esc(r.model)} & {r.grid.replace('_', chr(92) + '_')} \\\\" for r in sp.itertuples()]
lines += [r"\bottomrule", r"\end{tabular}}"]
(OUT / "q2_search_spaces.tex").write_text("\n".join(lines) + "\n")

v = pd.read_csv(T / "q2_validation_metrics.csv", index_col=0)
v.index = ["Dummy", "LogReg", "GaussianNB", "BernoulliNB", "kNN"]
v = v.drop(columns=["CV Macro-F1 (mean±std)"]).rename(columns={"val inference s": "inference s"}).astype(float).T
write(v, "q2_validation_metrics")

im = pd.read_csv(T / "q2_imbalance_interventions.csv", index_col=0)
im.columns = ["Acc.", "Bal. acc.", "Macro-F1", "R(<=50K)", "R(>50K)", "P(>50K)", "FN", "FP"]
im["FN"] = im["FN"].astype(int); im["FP"] = im["FP"].astype(int)
write(im, "q2_imbalance_interventions")

me = pd.read_csv(T / "q2_misclassified_examples.csv", index_col=0)
me = me[["error_type", "age", "education_num", "marital_status", "occupation", "relationship", "sex",
         "capital_gain", "hours_per_week", "p_gt50k"]]
me.columns = ["type", "age", "edu", "marital status", "occupation", "relationship", "sex", "cap. gain", "hours", "P(>50K)"]
me.index.name = "row"
write(me, "q2_misclassified_examples", size="scriptsize")

# ---------------- Q3
c = pd.read_csv(T / "q3_coefficients.csv", index_col=0)
c.columns = ["OLS", "Ridge (CV)", "Lasso (CV)", "Ridge (1-SE)", "Lasso (1-SE)"]
c.index = [i.replace("ocean_proximity_", "ocean: ") for i in c.index]
write(c, "q3_coefficients", fmt="{:,.0f}", size="footnotesize")

b = pd.read_csv(T / "q3_coef_bootstrap_stability.csv", header=[0, 1], index_col=0)
b = b.T.unstack(level=1)          # rows = model, columns = (feature, mean/std)
b.columns = [f"{f.replace('total_', '')} {st}" for f, st in b.columns]
b.index = [i.replace("(CV best)", "(CV)").replace("1-SE, a=1e+03", "1-SE, a=1000").replace("1-SE, a=", "1-SE a=") for i in b.index]
write(b, "q3_coef_bootstrap_stability", fmt="{:,.0f}", size="footnotesize")

r = pd.read_csv(T / "q3_largest_residuals.csv", index_col=0)
r = r[["latitude", "longitude", "median_income", "housing_median_age", "rooms_per_household", "ocean_proximity", "actual", "predicted", "residual"]]
r.columns = ["lat", "lon", "med. income", "age", "rooms/hh", "ocean", "actual", "predicted", "residual"]
for k in ["actual", "predicted", "residual"]:
    r[k] = r[k].map("{:,.0f}".format)
write(r, "q3_largest_residuals", fmt="{:.2f}", size="footnotesize")

p = pd.read_csv(T / "q3_partition_sizes.csv", index_col=0)
p["n"] = p["n"].astype(int)
write(p, "q3_partition_sizes", fmt="{:,.0f}")

# ---------------- Q4
cr = pd.read_csv(T / "q4_dt_criterion_comparison.csv", index_col=0)
cr.columns = ["CV F1", "CV std", "train F1", "max_depth", "min_leaf", "ccp_alpha"]
cr["max_depth"] = cr["max_depth"].map(lambda x: "None" if pd.isna(x) else str(int(x)))
cr["min_leaf"] = cr["min_leaf"].astype(int).astype(str); cr["ccp_alpha"] = cr["ccp_alpha"].map("{:g}".format)
write(cr, "q4_dt_criterion_comparison", fmt="{:.4f}")

cp = pd.read_csv(T / "q4_comparison.csv", index_col=0)
cp = cp[["CV Macro-F1", "CV std", "Macro-F1", "Accuracy", "ROC-AUC", "PR-AUC", "train time s", "inference time s (9,758 rows)"]]
cp.columns = ["CV F1", "CV std", "val F1", "val Acc.", "ROC-AUC", "PR-AUC", "train s", "infer. s"]
cp.index = [i.replace(" (Q2 ref)", " (Q2)") for i in cp.index]
write(cp, "q4_comparison")

# ---------------- Q5
cv = pd.read_csv(T / "q5_cv_comparison.csv", index_col=0)
cv.columns = ["F1 mean", "F1 std", "Acc. mean", "Acc. std", "AUC mean", "AUC std"]
write(cv, "q5_cv_comparison", fmt="{:.4f}")

pb = pd.read_csv(T / "q5_paired_bootstrap_final.csv")
pb = pb[["A", "B", "observed diff (A−B)", "CI low", "CI high", "P(diff≤0) in bootstrap"]]
pb.columns = ["A", "B", "Δ F1 (A−B)", "95% CI low", "95% CI high", "P(Δ≤0)"]
write(pb, "q5_paired_bootstrap", fmt="{:.4f}", index=False)

mc = pd.read_csv(T / "q5_mcda_table.csv", index_col=0)
mc.columns = ["val F1", "robust. F1", "interp. (1-5)", "train s", "infer. s", "simplicity (1-5)", "score"]
for k in ["interp. (1-5)", "simplicity (1-5)"]:
    mc[k] = mc[k].astype(int)
write(mc, "q5_mcda_table", fmt="{:.4f}")

te = pd.read_csv(T / "q5_test_results.csv", index_col=0)
te.columns = ["F1", "Acc.", "ROC-AUC", "PR-AUC", "R(>50K)", "P(>50K)", "val F1", "test−val"]
write(te, "q5_test_results", fmt="{:.4f}")

# ---------------- selected hyperparameters (all questions)
q4 = json.load(open(T / "q4_best_params.json"))
hp = [("Q2", "LogReg", "C = 1, class_weight = None"),
      ("Q2", "GaussianNB", f"var_smoothing = {g['GaussianNB (scaled+one-hot)']['clf__var_smoothing']} (upper edge of grid)"),
      ("Q2", "BernoulliNB", f"alpha = {g['BernoulliNB (binned+one-hot)']['clf__alpha']}, n_bins = {g['BernoulliNB (binned+one-hot)']['pre__num__bin__n_bins']}"),
      ("Q2", "kNN", f"k = {g['kNN']['clf__n_neighbors']}, weights = {g['kNN']['clf__weights']}"),
      ("Q3", "Ridge", "alpha = 0.316 (1-SE rule: 178)"),
      ("Q3", "Lasso", "alpha = 0.562 (1-SE rule: 1000)"),
      ("Q3", "Decision tree", "max_depth = 12, min_samples_leaf = 20"),
      ("Q3", "Random forest", "200 trees, max_depth = None, max_features = 0.33"),
      ("Q4", "Decision tree", "criterion = gini, max_depth = None, min_samples_leaf = 1, ccp_alpha = 1e-4 (depth 19, 127 leaves)"),
      ("Q4", "Random forest", f"n_estimators = {q4['RandomForest']['clf__n_estimators']}, max_depth = {q4['RandomForest']['clf__max_depth']}, max_features = {q4['RandomForest']['clf__max_features']}"),
      ("Q4", "AdaBoost (stumps)", f"n_estimators = {q4['AdaBoost']['clf__n_estimators']}, learning_rate = {q4['AdaBoost']['clf__learning_rate']} (both at upper edge of grid)"),
      ("Q4", "Gradient boosting", f"n_estimators = {q4['GradBoost']['clf__n_estimators']}, learning_rate = {q4['GradBoost']['clf__learning_rate']} (upper edge of grid), max_depth = 3")]
lines = [r"{\small", r"\begin{tabular}{llp{10.5cm}}", r"\toprule", r"Q & model & selected hyperparameters (5-fold CV on train) \\", r"\midrule"]
lines += [f"{q} & {esc(m)} & {esc(v)} \\\\" for q, m, v in hp]
lines += [r"\bottomrule", r"\end{tabular}}"]
(OUT / "selected_hyperparameters.tex").write_text("\n".join(lines) + "\n")
print("written:", sorted(f.name for f in OUT.glob("*.tex")))

# ---------------- remaining tables
q3 = pd.read_csv(T / "q3_validation_metrics.csv", index_col=0)
q3.columns = ["train RMSE", "CV RMSE", "val MAE", "val RMSE", "val R2"]
for k in q3.columns[:-1]:
    q3[k] = q3[k].map("{:,.0f}".format)
write(q3, "q3_validation_metrics", fmt="{:.3f}")

rb = pd.read_csv(T / "q5_robustness_missing_pivot.csv", index_col=0)
rb.columns = [f"miss {float(c):.0%}" if c[0].isdigit() else c for c in rb.columns]
rb = rb.rename(columns={"drop 0→0.5": "drop 0→50%", "mean over severities": "mean"})
write(rb, "q5_robustness_missing_pivot", fmt="{:.4f}")

nz = pd.read_csv(T / "q4_noise_importance_demo.csv", index_col=0)
nz.columns = ["impurity imp.", "impurity rank", "permutation (val)", "permutation rank"]
for k in ["impurity rank", "permutation rank"]:
    nz[k] = nz[k].astype(int)
write(nz, "q4_noise_importance_demo", fmt="{:.4f}")
print("extra tables written")
