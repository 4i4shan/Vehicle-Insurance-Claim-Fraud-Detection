# 🔍 Vehicle Insurance Claim Fraud Detection

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-orange?style=flat)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-yellow?style=flat&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat)

## 📌 Business Problem

Insurance fraud costs U.S. insurers an estimated **$80 billion annually**. Every fraudulent claim that slips through directly impacts premiums for honest policyholders. The goal of this project is to build a machine learning classification model that flags high-risk vehicle insurance claims for investigator review — reducing financial losses while minimizing disruption to legitimate claimants.

> **Key metric priority: Recall > Precision > Accuracy**  
> Missing a fraudulent claim (false negative) is far more costly than investigating a legitimate one (false positive).

---

## 📂 Dataset

| Property | Detail |
|---|---|
| Source | [Vehicle Claim Fraud Detection — Kaggle (Oracle)](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) |
| Records | 15,420 claims |
| Features | 33 columns (demographic, policy, incident, vehicle) |
| Target | `FraudFound_P` (0 = Legitimate, 1 = Fraud) |
| Fraud Rate | ~6% — heavily imbalanced |
| Missing Values | None |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.12 | Core language |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | Visualizations |
| Scikit-Learn | ML models & evaluation |
| XGBoost | Gradient boosting classifier |
| Imbalanced-Learn (SMOTE) | Class imbalance handling |
| Jupyter Notebook | Development environment |

---

## 🔄 Project Workflow

```
Data Loading → EDA → Feature Engineering → SMOTE → Model Training → Evaluation → Business Impact
```

### 1. Exploratory Data Analysis
- Class imbalance visualization (6% fraud rate identified)
- Fraud rate breakdown by: Vehicle Make, Accident Area, Fault, Police Report, Agent Type, Driver Rating
- Age distribution comparison: fraud vs legitimate claims
- Correlation matrix across numeric features

### 2. Feature Engineering & Preprocessing
- Dropped ID columns (`PolicyNumber`, `RepNumber`)
- Label encoded all 21 categorical features
- Stratified train/test split (75/25)

### 3. Handling Class Imbalance — SMOTE
Applied **SMOTE (Synthetic Minority Oversampling Technique)** exclusively on training data to avoid data leakage. Balanced the training set from 6% → 50% fraud rate.

### 4. Models Trained

| Model | Description |
|---|---|
| Logistic Regression | Interpretable baseline with `class_weight='balanced'` |
| Random Forest | 200-tree ensemble, handles non-linearity |
| XGBoost | Gradient boosting, best performer on tabular data |

### 5. Evaluation Metrics
- Recall (primary), Precision, F1 Score, AUC-ROC
- Confusion matrices for all 3 models
- ROC curves comparison

---

## 📊 Results

| Model | Recall | Precision | F1 Score | AUC-ROC |
|---|---|---|---|---|
| Logistic Regression | — | — | — | — |
| Random Forest | — | — | — | — |
| **XGBoost** | **—** | **—** | **—** | **—** |

> 📝 *Run the notebook to populate results — values depend on random seed and SMOTE sampling.*

---

## 💰 Business Impact (XGBoost on Test Set)

Using conservative assumptions:
- Average fraudulent claim value: **$15,000**
- Investigation cost per flagged claim: **$500**

| Metric | Value |
|---|---|
| Fraud cases caught (TP) | *see notebook* |
| False alarms (FP) | *see notebook* |
| Estimated savings | *see notebook* |
| Net benefit after investigation costs | *see notebook* |

---

## 🔑 Key Findings

- **Fault attribution** is the strongest predictor of fraud — third-party fault claims show significantly higher fraud rates
- **Claims without police reports** are disproportionately fraudulent
- **Rural accident areas** show higher fraud rates than urban
- **Driver Rating 4 (worst)** policyholders file fraudulent claims at a higher rate
- **Standard accuracy is misleading** on this dataset — a model predicting "legitimate" for every claim achieves 94% accuracy while catching zero fraud

---

## 💡 Recommendations

1. **Deploy XGBoost as a real-time scoring engine** — score claims at submission and auto-flag scores above threshold for review
2. **Lower decision threshold to 0.3** (vs default 0.5) to maximize recall given investigation capacity
3. **Prioritize rural + no-police-report + third-party-fault combinations** — highest fraud signal overlap
4. **Retrain quarterly** — fraud patterns evolve with new schemes
5. **Integrate external data** — vehicle history, credit scores, and prior claims databases to improve precision

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/4i4shan/Vehicle-Insurance-Fraud-Detection.git
cd Vehicle-Insurance-Fraud-Detection

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn jupyter

# 3. Launch notebook
jupyter notebook Insurance_Fraud_Detection.ipynb
```

> **Note:** If using Anaconda, activate your base environment first:  
> `conda activate base && conda install -c conda-forge imbalanced-learn xgboost -y`

---

## 📁 Repository Structure

```
Vehicle-Insurance-Fraud-Detection/
├── Insurance_Fraud_Detection.ipynb   # Main analysis notebook
├── fraud_oracle.csv                  # Dataset
└── README.md                         # Project documentation
```

---

## 👤 Author

**Ishaan Nakhare**  
M.S. Business Intelligence & Analytics — Stevens Institute of Technology (May 2026)  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/ishaan-nakhare)
[![GitHub](https://img.shields.io/badge/GitHub-4i4shan-black?style=flat&logo=github)](https://github.com/4i4shan)

---

*Part of an end-to-end insurance analytics portfolio — combining claims analysis, customer segmentation, and predictive modeling.*
