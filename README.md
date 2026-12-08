# CENG 463 – Machine Learning Take-Home Midterm

Fully reproducible code for all five questions.

## Layout
```
data/                     adult.csv, california_housing.csv (bundled copies), splits/adult_split.npz
src/common.py             loading, cleaning, fixed split, leakage-safe preprocessing (SEED = 42)
notebooks/Q1..Q5_*.ipynb  executed notebooks (outputs included)
notebooks/Q1..Q5_*.py     identical source in plain-Python "percent" format (jupytext)
results/figures/          all figures used in the report
results/tables/           all tables (.csv and LaTeX .tex fragments), best params, frozen config
results/models/           fitted pipelines saved by Q2/Q4 and reused by Q5
report/                   LaTeX source and compiled PDF
```

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks
# Q1 must run first (creates the split), Q5 last (loads models from Q2 and Q4); Q5c_bootstrap_supplement after Q5
for q in Q1_data_preparation Q2_classification Q3_regression Q4_trees_ensembles Q5_model_selection Q5c_bootstrap_supplement; do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 $q.ipynb
done
cd .. && python src/make_report_tables.py   # compact LaTeX tables for the report (results/tables/report/)
```
Each notebook can also be opened and run top-to-bottom in Jupyter. The `.py` files can be run directly
with `python Q1_data_preparation.py` from inside `notebooks/`.

## Data
* **Adult (Census Income)** – UCI Machine Learning Repository, Becker & Kohavi (1996).
  Copy obtained from `https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv`
  (all 48,842 rows of adult.data + adult.test, no header, `?` = missing).
* **California Housing** – Pace & Barry (1997), 1990 U.S. census, version with `ocean_proximity` and
  missing `total_bedrooms` as distributed with Géron, *Hands-On Machine Learning*:
  `https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv`.

SHA-256 of the bundled files:
```
21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2  data/adult.csv
8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e  data/california_housing.csv
```

## Environment used
Linux, 2 vCPU Intel Xeon @ 2.30 GHz, 7 GB RAM, no GPU. Python 3.13.18, scikit-learn 1.9.1.
Total run time of all notebooks ≈ 25 minutes on this machine.

## Protocol summary
* Seed 42 everywhere. Adult: stratified 60/20/20 split → 29,274 / 9,758 / 9,758 rows.
  California: 60/20/20 split stratified on target quintiles → 12,384 / 4,128 / 4,128.
* All fitted transformations live inside scikit-learn `Pipeline`s → fitted on the training data /
  training fold only.
* Hyperparameters: 5-fold CV on the training split. Validation split: model comparison, error analysis,
  robustness, bootstrap, multi-criteria selection. Test split: one evaluation of frozen candidates in Q5(e).
