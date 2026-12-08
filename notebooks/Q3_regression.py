# %% [markdown]
# # Q3 – Numerical Regression, Regularisation and Generalisation
# Dataset: California Housing (1990 census, block groups). Target = median_house_value (US$).

# %%
import sys, time, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, validation_curve, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.tree import DecisionTreeRegressor
from src.common import *

# %% [markdown]
# ## (a) Audit

# %%
X, y = load_housing()
print("shape:", X.shape, "| duplicates removed:", len(pd.read_csv(DATA / "california_housing.csv")) - len(X))
print("missing per column:\n", X.isna().sum()[X.isna().sum() > 0])
print("target summary:\n", y.describe().round(0))
print("target at cap (>=500001):", (y >= 500001).sum(), f"({100*(y >= 500001).mean():.2f}%)")
print("housing_median_age at cap (52):", (X.housing_median_age == 52).sum())
print(X.ocean_proximity.value_counts())

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(y, bins=60); axes[0].set_title("median_house_value"); axes[0].set_xlabel("US$")
axes[1].hist(np.log(y), bins=60); axes[1].set_title("log(median_house_value)")
sc = axes[2].scatter(X.longitude, X.latitude, c=y, s=2, cmap="viridis"); plt.colorbar(sc, ax=axes[2])
axes[2].set_title("target by location")
plt.tight_layout(); plt.savefig(FIG / "q3_target_distribution.png", dpi=150); plt.close()

# %%
def add_ratios(df):
    """Row-wise engineered features (no statistics learned -> cannot leak)."""
    df = df.copy()
    df["rooms_per_household"] = df.total_rooms / df.households
    df["bedrooms_per_room"] = df.total_bedrooms / df.total_rooms
    df["population_per_household"] = df.population / df.households
    return df

num_df = add_ratios(X).drop(columns=HOUSING_CAT).assign(target=y)
corr = num_df.corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar(im)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
plt.title("Pearson correlation (full data, descriptive only)"); plt.tight_layout()
plt.savefig(FIG / "q3_correlation_matrix.png", dpi=150); plt.close()
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
high = pairs[pairs.abs() > 0.8].sort_values(key=abs, ascending=False).rename("r").to_frame()
save_table(high, "q3_high_correlation_pairs")
print(high)

# %%
# Outliers (IQR rule) on ratio features – flagged, not removed
o = add_ratios(X)[["rooms_per_household", "population_per_household", "bedrooms_per_room"]]
q1, q3 = o.quantile(.25), o.quantile(.75); iqr = q3 - q1
out_counts = ((o < q1 - 3 * iqr) | (o > q3 + 3 * iqr)).sum().rename("n_extreme (3×IQR)")
out_tab = pd.concat([out_counts, o.max().rename("max"), o.median().rename("median")], axis=1)
save_table(out_tab, "q3_outliers")
out_tab

# %% [markdown]
# ### Partitions: 60/20/20, stratified on target quintiles (seed 42)

# %%
bins = pd.qcut(y, 5, labels=False)
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=bins, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=bins.loc[y_tmp.index], random_state=SEED)
part = pd.DataFrame({"n": [len(y_tr), len(y_va), len(y_te)], "target mean": [y_tr.mean(), y_va.mean(), y_te.mean()],
                     "target std": [y_tr.std(), y_va.std(), y_te.std()]}, index=["train", "validation", "test"])
save_table(part, "q3_partition_sizes", float_fmt="%.1f")
part

# %%
NUM = list(add_ratios(X).drop(columns=HOUSING_CAT).columns)
def prep(scale=True):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    ct = ColumnTransformer([("num", Pipeline(num), NUM),
                            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), HOUSING_CAT)],
                           verbose_feature_names_out=False)
    return Pipeline([("ratios", FunctionTransformer(add_ratios)), ("ct", ct)])
cv = KFold(5, shuffle=True, random_state=SEED)

# %% [markdown]
# ## (b) Models  (hyperparameters by 5-fold CV on train, metric = RMSE)

# %%
alphas_ridge = np.logspace(-3, 5, 33)
alphas_lasso = np.logspace(-2, 4.5, 27)   # target in dollars -> alpha on dollar scale
specs = {
    "Dummy (mean)": (Pipeline([("pre", prep()), ("m", DummyRegressor())]), {}),
    "OLS": (Pipeline([("pre", prep()), ("m", LinearRegression())]), {}),
    "Ridge": (Pipeline([("pre", prep()), ("m", Ridge())]), {"m__alpha": alphas_ridge}),
    "Lasso": (Pipeline([("pre", prep()), ("m", Lasso(max_iter=50000))]), {"m__alpha": alphas_lasso}),
    "DecisionTree": (Pipeline([("pre", prep(scale=False)), ("m", DecisionTreeRegressor(random_state=SEED))]),
                     {"m__max_depth": [4, 6, 8, 10, 12, 15], "m__min_samples_leaf": [1, 5, 20]}),
    "RandomForest": (Pipeline([("pre", prep(scale=False)), ("m", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED))]),
                     {"m__max_depth": [10, 20, None], "m__max_features": [0.33, 1.0]}),
}
searches = {}
for name, (pipe, grid) in specs.items():
    t0 = time.time()
    gs = GridSearchCV(pipe, grid or {"pre__ct__num__impute__strategy": ["median"]},
                      scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1)
    gs.fit(X_tr, y_tr); searches[name] = gs
    print(f"{name:14s} CV RMSE={-gs.best_score_:,.0f} ± {gs.cv_results_['std_test_score'][gs.best_index_]:,.0f}  "
          f"params={gs.best_params_}  ({time.time()-t0:.1f}s)")

# %% [markdown]
# ## (e) Validation metrics (US$)

# %%
rows, val_pred = {}, {}
for name, gs in searches.items():
    m = gs.best_estimator_
    ptr, pva = m.predict(X_tr), m.predict(X_va); val_pred[name] = pva
    rows[name] = {"train RMSE": mean_squared_error(y_tr, ptr) ** .5, "CV RMSE": -gs.best_score_,
                  "val MAE": mean_absolute_error(y_va, pva), "val RMSE": mean_squared_error(y_va, pva) ** .5,
                  "val R2": r2_score(y_va, pva)}
met = pd.DataFrame(rows).T
save_table(met, "q3_validation_metrics", float_fmt="%.3f")
met.round(3)

# %% [markdown]
# ## (c) Under/over-fitting: complexity and learning curves

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
# 1) polynomial degree (OLS, almost no regularisation)
degs = [1, 2, 3, 4]
poly = Pipeline([("pre", prep()), ("poly", PolynomialFeatures(include_bias=False)), ("sc", StandardScaler()), ("m", Ridge(alpha=1e-6))])
tr_s, va_s = validation_curve(poly, X_tr, y_tr, param_name="poly__degree", param_range=degs, cv=cv,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
axes[0].plot(degs, -tr_s.mean(1), "o-", label="train"); axes[0].plot(degs, -va_s.mean(1), "o-", label="CV validation")
poly_r = Pipeline([("pre", prep()), ("poly", PolynomialFeatures(include_bias=False)), ("sc", StandardScaler()), ("m", Ridge(alpha=100))])
_, va_r = validation_curve(poly_r, X_tr, y_tr, param_name="poly__degree", param_range=degs, cv=cv,
                           scoring="neg_root_mean_squared_error", n_jobs=-1)
axes[0].plot(degs, -va_r.mean(1), "s--", label="CV validation, Ridge alpha=100")
axes[0].set_yscale("log"); axes[0].set_xlabel("polynomial degree"); axes[0].set_title("Linear model + polynomial features")
poly_tab = pd.DataFrame({"degree": degs, "train RMSE": -tr_s.mean(1), "CV RMSE": -va_s.mean(1), "CV RMSE median fold": -np.median(va_s, 1),
                         "CV RMSE (Ridge a=100)": -va_r.mean(1)})
# 2) tree depth
depths = list(range(1, 26, 2))
tree = Pipeline([("pre", prep(False)), ("m", DecisionTreeRegressor(random_state=SEED))])
tr_s, va_s = validation_curve(tree, X_tr, y_tr, param_name="m__max_depth", param_range=depths, cv=cv,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
axes[1].plot(depths, -tr_s.mean(1), "o-", label="train"); axes[1].plot(depths, -va_s.mean(1), "o-", label="CV validation")
axes[1].fill_between(depths, -va_s.mean(1) - va_s.std(1), -va_s.mean(1) + va_s.std(1), alpha=.2, color="tab:orange")
axes[1].set_xlabel("max_depth"); axes[1].set_title("Decision tree depth")
depth_tab = pd.DataFrame({"max_depth": depths, "train RMSE": -tr_s.mean(1), "CV RMSE": -va_s.mean(1), "CV RMSE std": va_s.std(1)})
# 3) learning curve: training-set size
sizes, tr_s, va_s = learning_curve(searches["DecisionTree"].best_estimator_, X_tr, y_tr, cv=cv,
                                   train_sizes=np.linspace(.05, 1, 8), scoring="neg_root_mean_squared_error", n_jobs=-1)
_, tr_l, va_l = learning_curve(searches["Ridge"].best_estimator_, X_tr, y_tr, cv=cv,
                               train_sizes=np.linspace(.05, 1, 8), scoring="neg_root_mean_squared_error", n_jobs=-1)
axes[2].plot(sizes, -tr_s.mean(1), "o-", c="tab:blue", label="tree train"); axes[2].plot(sizes, -va_s.mean(1), "o--", c="tab:blue", label="tree CV")
axes[2].plot(sizes, -tr_l.mean(1), "s-", c="tab:green", label="ridge train"); axes[2].plot(sizes, -va_l.mean(1), "s--", c="tab:green", label="ridge CV")
axes[2].set_xlabel("training examples"); axes[2].set_title("Learning curves (tuned models)")
for a in axes: a.set_ylabel("RMSE (US$)"); a.legend(fontsize=8); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "q3_complexity_learning_curves.png", dpi=150); plt.close()
save_table(poly_tab, "q3_poly_degree_curve", float_fmt="%.0f", index=False)
save_table(depth_tab, "q3_tree_depth_curve", float_fmt="%.0f", index=False)
print(poly_tab.round(0)); print(depth_tab.round(0))

# %% [markdown]
# ## (d) Ridge vs Lasso: shrinkage, sparsity, correlated predictors

# %%
def one_se_alpha(nm):
    """Largest alpha whose CV RMSE is within one standard error of the best (simpler model, same accuracy)."""
    r = pd.DataFrame(searches[nm].cv_results_)
    rmse, se = -r.mean_test_score, r.std_test_score / np.sqrt(cv.get_n_splits())
    b = rmse.idxmin()
    return float(r.loc[rmse <= rmse[b] + se[b], "param_m__alpha"].astype(float).max())
feat_names = list(searches["OLS"].best_estimator_[0]["ct"].get_feature_names_out())
def coefs(model_cls, alpha):
    m = Pipeline([("pre", prep()), ("m", model_cls(alpha=alpha, **({"max_iter": 50000} if model_cls is Lasso else {})))]).fit(X_tr, y_tr)
    return m[-1].coef_
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for ax, (cls, al, nm) in zip(axes[:2], [(Ridge, alphas_ridge, "Ridge"), (Lasso, alphas_lasso, "Lasso")]):
    path = np.array([coefs(cls, a) for a in al])
    for j, f in enumerate(feat_names):
        ax.semilogx(al, path[:, j], label=f, lw=2.2 if f in ("total_rooms", "total_bedrooms", "households", "population") else .8)
    ax.axvline(searches[nm].best_params_["m__alpha"], ls="--", c="k"); ax.set_xlabel("alpha")
    ax.axvline(one_se_alpha(nm), ls=":", c="r"); ax.set_ylabel("coefficient (US$ per 1 SD)")
    ax.set_title(f"{nm} coefficient path (-- CV best, : 1-SE)")
axes[0].legend(fontsize=6, ncol=2)
for nm, c in [("Ridge", "tab:blue"), ("Lasso", "tab:orange")]:
    r = pd.DataFrame(searches[nm].cv_results_)
    axes[2].errorbar(r.param_m__alpha.astype(float), -r.mean_test_score, yerr=r.std_test_score, label=nm, c=c, capsize=2)
axes[2].set_xscale("log"); axes[2].set_xlabel("alpha"); axes[2].set_ylabel("CV RMSE"); axes[2].legend(); axes[2].set_title("CV error vs regularisation")
plt.tight_layout(); plt.savefig(FIG / "q3_ridge_lasso_paths.png", dpi=150); plt.close()

a_r1, a_l1 = one_se_alpha("Ridge"), one_se_alpha("Lasso")
print(f"1-SE alphas: Ridge={a_r1:.3g}, Lasso={a_l1:.3g}")
fitted = {"OLS": searches["OLS"].best_estimator_, "Ridge (CV best)": searches["Ridge"].best_estimator_,
          "Lasso (CV best)": searches["Lasso"].best_estimator_,
          f"Ridge (1-SE, a={a_r1:.3g})": Pipeline([("pre", prep()), ("m", Ridge(alpha=a_r1))]).fit(X_tr, y_tr),
          f"Lasso (1-SE, a={a_l1:.3g})": Pipeline([("pre", prep()), ("m", Lasso(alpha=a_l1, max_iter=50000))]).fit(X_tr, y_tr)}
coef_tab = pd.DataFrame({nm: m[-1].coef_ for nm, m in fitted.items()}, index=feat_names)
coef_tab.loc["# non-zero"] = (coef_tab.abs() > 1e-8).sum()
coef_tab.loc["L2 norm"] = np.sqrt((coef_tab.iloc[:-1] ** 2).sum())
coef_tab.loc["val RMSE"] = [mean_squared_error(y_va, m.predict(X_va)) ** .5 for m in fitted.values()]
save_table(coef_tab, "q3_coefficients", float_fmt="%.1f")
print("Ridge alpha*:", searches["Ridge"].best_params_, "| Lasso alpha*:", searches["Lasso"].best_params_)
coef_tab.round(1)

# %%
# Coefficient instability under correlated predictors: bootstrap the training set 30 times
rng = np.random.RandomState(SEED)
corr_feats = ["total_rooms", "total_bedrooms", "households", "population"]
idx = [feat_names.index(f) for f in corr_feats]
boot = {nm: [] for nm in fitted}
for b in range(30):
    s = rng.choice(len(y_tr), len(y_tr), replace=True)
    for nm in boot:
        f = clone(fitted[nm]).fit(X_tr.iloc[s], y_tr.iloc[s])
        boot[nm].append(f[-1].coef_[idx])
stab = pd.concat({nm: pd.DataFrame(np.array(v), columns=corr_feats).agg(["mean", "std"]).T for nm, v in boot.items()}, axis=1)
save_table(stab, "q3_coef_bootstrap_stability", float_fmt="%.0f")
stab.round(0)

# %% [markdown]
# ## (e) Diagnostic plots and largest residuals

# %%
best_name = met.drop(index="Dummy (mean)")["CV RMSE"].idxmin()
print("best model by CV RMSE:", best_name)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for row, nm in enumerate([best_name, "Ridge"]):
    p = val_pred[nm]; res = y_va.values - p
    axes[row, 0].scatter(y_va, p, s=3, alpha=.4); axes[row, 0].plot([0, 5.2e5], [0, 5.2e5], "k--")
    axes[row, 0].set_xlabel("actual"); axes[row, 0].set_ylabel("predicted"); axes[row, 0].set_title(f"{nm}: predicted vs actual (val)")
    axes[row, 1].scatter(p, res, s=3, alpha=.4); axes[row, 1].axhline(0, c="k", ls="--")
    axes[row, 1].set_xlabel("predicted"); axes[row, 1].set_ylabel("residual (actual − predicted)"); axes[row, 1].set_title(f"{nm}: residuals vs predicted")
plt.tight_layout(); plt.savefig(FIG / "q3_pred_vs_actual_residuals.png", dpi=150); plt.close()

# %%
p = val_pred[best_name]
rv = add_ratios(X_va).assign(actual=y_va, predicted=p.round(0), residual=(y_va - p).round(0))
rv["abs_res"] = rv.residual.abs()
top = rv.nlargest(10, "abs_res")[["longitude", "latitude", "housing_median_age", "median_income", "rooms_per_household",
                                  "population_per_household", "ocean_proximity", "households", "actual", "predicted", "residual"]]
save_table(top, "q3_largest_residuals", float_fmt="%.2f")
print("share of top-50 |residual| at the 500001 cap:", (rv.nlargest(50, "abs_res").actual >= 500001).mean())
print("mean residual for capped targets:", rv.loc[rv.actual >= 500001, "residual"].mean().round(0),
      "| uncapped:", rv.loc[rv.actual < 500001, "residual"].mean().round(0))
# residual spread by predicted-value decile (heteroscedasticity check)
rv["pred_decile"] = pd.qcut(rv.predicted, 10, labels=False)
het = rv.groupby("pred_decile").agg(mean_pred=("predicted", "mean"), res_std=("residual", "std"), mean_res=("residual", "mean"))
save_table(het, "q3_residual_by_decile", float_fmt="%.0f")
print(het.round(0))
top
