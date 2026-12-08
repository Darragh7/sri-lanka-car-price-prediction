# Sri Lanka Used Car Price Prediction

Regression pipeline that estimates the asking price of a used car in Sri Lanka from classified-ad data, built with scikit-learn. The selected k-NN model achieves a **test MAE of ≈ Rs 1.08 million (about 16% of the mean price)**, versus ≈ Rs 5.06 million for a mean-predictor baseline.

## Problem

Given a car's brand, model, year, mileage, engine capacity, condition, transmission, body type, fuel type and location, predict a fair listing price. An accurate estimate helps a seller avoid pricing too low (lost value) or too high (no buyers).

## Data

- Used-car listings from the Sri Lankan classifieds site ikman.lk, collected in 2021: **18,938 rows × 19 columns** (price, brand, model, edition, year, condition, transmission, body, fuel, engine capacity, mileage, location, listing text/metadata).
- After cleaning: **16,795 rows × 13 columns** → 80/20 development/test split (13,436 / 3,359 rows); the development set is split 75/25 into train/validation.
- The raw data is **not included** in this repository (third-party scraped content). To reproduce, place the CSV at `data/dataset_vehicles.csv` (see [`data/README.md`](data/README.md)).

## Approach

1. **Cleaning:** strip currency/unit characters from `Price`, `Capacity` and `Mileage`; drop redundant or free-text columns (title, sub-title, seller fields, description, edition); drop rows with missing body type, "Other brand" and implausibly priced vintage cars; merge near-duplicate categories (e.g. *Recondition* → *Used*, *Tiptronic* → *Automatic*).
2. **Feature engineering** (custom scikit-learn transformers): effective age (mileage per year), log-mileage, age², engine-capacity-per-age.
3. **Pipeline:** `ColumnTransformer` (imputation, scaling, one-hot encoding) → estimator, tuned with `GridSearchCV` on a hold-out validation split.
4. **Models compared:** Dummy baseline, Ridge, k-NN, truncated-SVD + k-NN, decision tree, random forest.

## Results

| Metric (LKR) | Value | Notebook source |
|---|---|---|
| Test MAE (selected k-NN, k=6) | **1,084,914** | final evaluation cell |
| Validation MAE (selected model) | 1,093,322 | cross-validate cell before the test evaluation |
| Training MAE (selected model) | 850,050 | same cell |
| Dummy (mean predictor) MAE | 5,057,695 | `DummyRegressor` cell |

Selected hyper-parameters: k = 6, `StandardScaler`, age² feature enabled (other engineered features disabled).

Validation comparison of the candidate models (values taken from the notebook's saved result outputs):

| Model | Training MAE | Validation MAE |
|---|---|---|
| k-NN (selected) | 850,050 | 1,093,322 |
| k-NN, fewer features | 914,616 | 1,175,684 |
| Truncated SVD + k-NN | 921,186 | 1,178,516 |
| Decision tree | 310,050 | 1,053,943 |
| Decision tree (depth-limited) | 1,010,413 | 1,221,786 |
| Random forest | 328,912 | 916,695 |

![Model comparison](reports/figures/model_comparison.png)

![Price vs year](reports/figures/price_vs_year.png)

![Correlation heatmap with engineered features](reports/figures/correlation_heatmap_engineered.png)

Note: the random forest had the lowest validation MAE but showed a large train/validation gap; k-NN was selected as the better-balanced model (least over/under-fitting), and only k-NN was evaluated on the test set.

## Key learnings and next steps

- Year, mileage and engine capacity are the strongest price signals, with non-linear (roughly exponential) relationships.
- Prices are heavy-tailed; a log-transformed target and/or a quantile-based error metric would likely help.
- Next: gradient-boosted trees, text features from listing descriptions, a time-aware split, and removing identifier-like columns (listing URL) from the feature set.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# add data/dataset_vehicles.csv, then
jupyter lab notebooks/used_car_price_prediction.ipynb
```

The notebook was executed end to end on a laptop in about 3 minutes (185 s, as recorded in the notebook).

## Tech stack

Python, pandas, NumPy, scikit-learn, seaborn, Matplotlib, Jupyter.

---
© Darragh O'Keeffe. All rights reserved.
