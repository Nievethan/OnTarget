# Experiment index

Every number reported in the README, report and presentation comes from a file in this folder. Each file is written by a numbered section of `OnTarget_training_Working_Model.ipynb`; rerunning the notebook top to bottom regenerates all of them.

## Shared setup (all experiments)

- **Data:** StatsBomb Open Data (https://github.com/hudl/open-data), source commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`; 106,717 non-penalty shots after preprocessing (Section 2).
- **Split:** match-disjoint `GroupShuffleSplit`, split seed 42: train 74,597 / validation 15,850 / test 16,270 shots (Section 3.3).
- **Scaling:** `StandardScaler` fitted on the training split only (Section 4.2).
- **Global seed:** 42, set for `random`, NumPy and PyTorch in Section 1.1. Repeated runs re-seed all three inside `train_mlp_with_seed` (Section 9.1), including the DataLoader shuffle generator.
- **Environment:** Python 3.13.16, PyTorch 2.14.1+cu130, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3 (`environment_and_data.json`).

## Model configurations

| Model | Configuration | Where |
|---|---|---|
| Logistic regression (baseline) | scikit-learn `LogisticRegression`, solver `lbfgs`, `max_iter=1000`, 37 features | Section 5 |
| OnTarget MLP | 37 → 64 → 32 → 1, ReLU, `BCEWithLogitsLoss`, Adam lr 0.001, batch 64, max 50 epochs, early stopping patience 7 | Sections 6–7 |
| Constant baseline | Predicts the training-set goal rate for every shot | Sections 8, 12 |
| StatsBomb xG | StatsBomb's own xG value, used as an external reference only (never a model input) | Sections 8, 12 |

Per-run configurations (model, seed, dropped features, training settings) and metrics for all 30 repeated runs are logged in `experiment_runs.json`.

## Experiments

| # | Experiment | Notebook section | Seeds | Configuration and log | Outputs |
|---|---|---|---|---|---|
| E1 | Logistic regression learning curve | 5.5 | 42 | training-size fractions in `learning_curve_logistic.json` | `learning_curve_logistic.json`, `.png` |
| E2 | MLP training (main model) | 7.3–7.4 | 42 | settings in `val_metrics.json` → `mlp_settings`; per-epoch train/validation loss log in `learning_curve_mlp.json` | `learning_curve_mlp.json`, `.png` |
| E3 | Validation comparison and calibration | 8.1–8.3 | 42 | `val_metrics.json` (includes settings and feature list) | `val_metrics.json`, `calibration_val.png` |
| E4 | Seed robustness | 9.2 | 0, 1, 2, 3, 4 | `experiment_runs.json` (variant `Full (all features)`) | `seed_robustness.json` |
| E5 | Defender feature ablation (controlled) | 10.1 | 0, 1, 2, 3, 4 per variant | `experiment_runs.json` (`dropped_features` per run) | `ablation.json` |
| E6 | Error analysis | 11.1–11.2 | 42 (main models) | subgroup definitions in Section 11 | `error_analysis_groups.json`, `validation_error_examples.csv` |
| E7 | Final held-out test | 12.1–12.3 | 42 | final models from E2 / Section 5 | `test_metrics.json`, `test_*.png` |
| E8 | Saved models and inference check | 13.1 | 42 | `models/model_config.json` | `models/`, `demo_examples/heldout_shots_12.csv` |
| E9 | Soccer visualizations | 14.2–14.6 | 42 | | `soccer_visualizations/` |

## Key reported numbers

**E2 — MLP training:** best validation loss 0.2622 at epoch 6; early stopping ended training after epoch 13. Source: `learning_curve_mlp.json`.

**E3 — Validation set** (15,850 shots). Source: `val_metrics.json`.

| Model | Log Loss | Brier | ROC-AUC |
|---|---:|---:|---:|
| Constant (base rate) | 0.3284 | 0.0912 | 0.5000 |
| Logistic Regression | 0.2648 | 0.0760 | 0.8094 |
| MLP | 0.2623 | 0.0754 | 0.8120 |
| StatsBomb xG (reference) | 0.2638 | 0.0749 | 0.8089 |

**E7 — Held-out test set** (16,270 shots, goal rate 0.1041). Source: `test_metrics.json`.

| Model | Log Loss | Brier | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|
| Constant Baseline | 0.3339 | 0.0932 | 0.5000 | 0.1041 |
| Logistic Regression | 0.2678 | 0.0764 | 0.8038 | 0.4111 |
| OnTarget MLP | 0.2654 | 0.0757 | 0.8081 | 0.4184 |
| StatsBomb xG (Reference) | 0.2650 | 0.0750 | 0.8086 | 0.4343 |

**E4 — Seed robustness** (validation Log Loss over seeds 0–4). Source: `seed_robustness.json`.

| Model | Mean | Std. dev. |
|---|---:|---:|
| Logistic regression | 0.26477 | 0.00000 |
| MLP | 0.26204 | 0.00008 |

Logistic regression is deterministic (`lbfgs` on a fixed split), so its spread is zero. The MLP–baseline gap (0.00273) is about 36× the MLP's seed-to-seed standard deviation.

**E5 — Ablation** (validation Log Loss, mean of 5 seeds). Source: `ablation.json`.

| Feature set | MLP | Logistic regression |
|---|---:|---:|
| Full (all features) | 0.26204 | 0.26477 |
| A: no defenders_in_cone | 0.26432 | 0.26705 |
| B: no freeze-frame features | 0.27053 | 0.27293 |

