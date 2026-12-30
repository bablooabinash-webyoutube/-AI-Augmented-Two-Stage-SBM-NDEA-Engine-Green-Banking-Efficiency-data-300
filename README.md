# AI-Augmented Two-Stage SBM-NDEA Engine: Green Banking Efficiency (300 Branches)

An educational platform combining **Tone's Two-Stage Network Slack-Based Measure (SBM-NDEA)** with **Random Forest** and **scikit-learn MLP** surrogate models in an interactive Streamlit + Plotly dashboard.

> **Synthetic Dataset Notice:** All 300 branches in `bank_efficiency_data.csv` and `True_Archetype` labels are simulated for educational demonstration — not real bank data.

## Dashboard Tour (View-Only Preview)

Anyone can explore all 4 interactive Streamlit + Plotly tabs right here on GitHub (read-only — no setup needed):

### Tab 1 — Branch Audit & Prescriptive Targets (`BR_001`: 53.1%, Needs Adjustments)
![Tab 1 Branch Audit and Targets](docs/images/tab1_branch_audit.png)

### Tab 2 — Network Insights, XAI & Held-Out Validation (`n=60` Test)
![Tab 2 Network Insights, XAI and Validation](docs/images/tab2_insights_xai.png)

### Tab 3 — Live AI Scenario Simulator (RF & MLP Side-by-Side)
![Tab 3 Live AI Scenario Simulator](docs/images/tab3_simulator.png)

### Tab 4 — Custom Bank Health Audit & Executive Report
![Tab 4 Custom Bank Health Audit](docs/images/tab4_health_audit.png)

## Quantitative Result Charts

### Held-Out Surrogate Model Performance (`n=60` Test Split)
![SBM surrogate RMSE and R2 comparison](docs/images/surrogate_validation.png)

### Regressor vs. Classifier Feature Importance
![Side-by-side regressor and classifier feature importance](docs/images/xai_reg_vs_cls.png)

### SBM Efficiency Distribution Across Synthetic Groups
![SBM efficiency histogram across 300 branches](docs/images/efficiency_distribution.png)

## Two-Stage Network Architecture
```text
[ Operational Inputs ]             [ Intermediate Measures ]                 [ Final Outputs ]
(Stage 1)                          (Stage 1 -> Stage 2)                      (Stage 2)

x1: Operational Cost ($M)   ──┐                                         ┌──► y1: Green Revenue ($M)
                              ├──► [ STAGE 1: GREEN CONVERSION ] ───────┼──►
x2: FTE Staff Count         ──┘     z1: Green Deposits ($M)             └──► y2: Carbon NPLs ($M, risk penalty)
                                    z2: ESG Accounts
```

## Honest Surrogate Evaluation (80/20 Stratified Split, `n=240` train / `n=60` test)
Results computed directly by `python train.py` and saved in `models/metrics.json`:

### Regression (`E0_NonOriented` efficiency score — lower MAE/RMSE is better)
| Model | Test MAE | Test RMSE | Test R² |
| :--- | ---: | ---: | ---: |
| `mean_baseline` | 0.1198 | 0.1491 | -0.0005 |
| `random_forest` | 0.0279 | 0.0405 | 0.9263 |
| `mlp_sklearn` (`StandardScaler` + `MLP(64,32)`) | 0.0350 | 0.0463 | 0.9035 |

### Classification (synthetic `True_Archetype` group)
| Model | Test Accuracy | Test Macro-F1 |
| :--- | ---: | ---: |
| `most_frequent_baseline` | 0.4000 | 0.1905 |
| `random_forest` | 1.0000 | 1.0000 |

> **Key honesty notes:**
> - Only **1 of 300** branches has zero SBM slacks (range of `E0_NonOriented`: `0.1064`–`0.8962`). Earlier code mapped synthetic `Archetype_A` (including `BR_001` at `53.1%` and `BR_002` at `47.3%`) to `'Efficient'`, hiding real reduction targets. Now frontier status is checked strictly from actual SBM scores/slacks (`E0 >= 0.99` or zero slacks).
> - Surrogates approximate the LP scores on synthetic data — do not assume identical accuracy on real banking networks.

## Key Fixes in This Version
- **Fixed `scikit-learn` pickle crash:** Old root `sbm_rf_model.joblib` was pickled in `scikit-learn 1.7.2` and threw `TypeError` on `1.10.0`. `train.py` writes fresh pinned models to `models/surrogates.joblib` + `models/metrics.json`.
- **Wired up MLP side-by-side with RF** in Tabs 3 & 4 (previously `mlp_reg` and `scaler` were loaded and never used).
- **Removed unused `torch`** from `requirements.txt` (the saved MLP surrogate is `sklearn.neural_network.MLPRegressor`).
- **Restored Tab 4's missing Executive Diagnostic & Action Plan + 300-Branch Network Average table.**
- **Completed truncated `README.md`**, separated regressor (`y1_GreenRevenue` = **76.7%**) vs. classifier feature importance in Tab 2, updated Streamlit `width="stretch"`, added `.gitignore`, pinned `requirements.txt`, and added offline `pytest` checks.

*(Legacy files `ml_train.csv.csv` and root `sbm_*.joblib` were left untouched for reference — you may optionally delete them once satisfied.)*

## Quickstart
```bash
pip install -r requirements.txt
python train.py                        # trains RF + MLP surrogates & writes models/metrics.json
python -m pytest -v                    # runs offline data, frontier & reload tests
streamlit run StreamlitGreenBankCode.py
```
