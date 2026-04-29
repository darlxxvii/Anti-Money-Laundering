# Anti-Money Laundering: Money Mule Detection

A machine learning system for detecting money mule (dropper) accounts in banking transactions. Built as a binary classification solution for a financial compliance department that needed to replace an over-flagging rules-based system.

## Problem Statement

Financial compliance teams face a core trade-off: traditional rule-based AML systems generate excessive false positives, blocking legitimate active customers (freelancers, crypto traders) while still missing sophisticated mule accounts. This project builds a classifier that identifies money mules with high precision and recall, minimizing unnecessary customer friction.

**Target variable:** `Is_Mule` — whether a bank account belongs to a money mule (1) or a legitimate customer (0).

## Dataset

- **Source:** `money_mule_dataset_1.csv` — 50,000 synthetic banking records
- **Class imbalance:** ~5% positive (mule) class
- **Features:** account age, transaction volume, inter-transaction timing, compliance flags, end-of-day balance

| Feature | Description |
|---|---|
| `Account_Age_Days` | Days since account opening |
| `Transaction_Volume_USD` | Total transaction volume in USD |
| `Avg_Time_Between_Trans_Min` | Average minutes between transactions |
| `Flags_Last_6M` | Number of compliance flags in last 6 months |
| `Avg_End_Day_Balance` | Average end-of-day account balance |

## Project Structure

```
├── 01_eda_preprocessing.ipynb   # EDA, missing value handling, feature engineering
├── 02_training_evaluation.ipynb # Model training, hyperparameter tuning, comparison
├── money_mule_dataset_1.csv     # Raw dataset (50,000 records)
└── cleaned_data.csv             # Processed dataset with engineered features
```

## Methodology

### 1. EDA & Preprocessing
- Removed rows with missing values (~6.8% of data → 46,595 clean records)
- Identified key behavioral patterns separating mules from legitimate customers:
  - Mule accounts are **much younger** (avg. 30 days vs. 1,491 days)
  - **Transaction volume ~4.7× higher** ($45,238 vs. $9,599)
  - **Inter-transaction time ~560× shorter** (7.5 min vs. 4,234 min)
  - **End-of-day balance ~65× lower** ($101 vs. $6,560)

### 2. Feature Engineering
Two derived features created to capture money-transit behavior:

| Feature | Formula | Interpretation |
|---|---|---|
| `Volume_Per_Day` | `Transaction_Volume / (Account_Age + 1)` | Daily turnover intensity |
| `Balance_To_Volume` | `Avg_Balance / (Transaction_Volume + 1)` | How much money stays in the account |

Mules: `Volume_Per_Day` avg = **2,773** vs. legitimate: **10** — a 277× difference.

### 3. Modeling
Five models trained and compared using **PR-AUC** as the primary metric (most informative under class imbalance):

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9957 | 1.0000 | 0.9979 | 1.0000 | 1.000 |
| Decision Tree | 1.0000 | 0.9979 | 0.9989 | 0.9989 | 0.998 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000 |
| XGBoost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.000 |
| **XGBoost (tuned)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.000** |

Best hyperparameters (GridSearchCV, 3-fold stratified CV): `learning_rate=0.05`, `max_depth=4`, `n_estimators=100`.

### 4. Feature Importance

Both Random Forest and XGBoost agree on the most discriminative features:
1. `Account_Age_Days` — newly opened accounts are the strongest mule signal
2. `Volume_Per_Day` — engineered feature; high daily turnover is highly suspicious
3. `Avg_Time_Between_Trans_Min` — rapid successive transactions
4. `Transaction_Volume_USD` — large total volume relative to account age
5. `Avg_End_Day_Balance` — money transits through, nothing stays

## Tech Stack

- **Python 3.10+**
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — preprocessing, Logistic Regression, Decision Tree, Random Forest, GridSearchCV
- `xgboost` — gradient boosting classifier
- `matplotlib`, `seaborn` — visualization

## How to Run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
```

Run notebooks in order:
1. `01_eda_preprocessing.ipynb` — generates `cleaned_data.csv`
2. `02_training_evaluation.ipynb` — trains and evaluates all models

## Key Findings

- Engineered features (`Volume_Per_Day`, `Balance_To_Volume`) were critical — they distilled the core money-mule behavioral pattern (fast in, fast out) into single numbers that tree-based models could split on cleanly.
- **PR-AUC** outperforms accuracy and ROC-AUC as an evaluation metric here: with 95% of records being legitimate customers, a naive "predict all legitimate" model achieves 95% accuracy while being completely useless for compliance.
- Recommended production model: **XGBoost (tuned)** — best generalization, built-in regularization, and interpretable feature importance for compliance officer explainability requirements.
