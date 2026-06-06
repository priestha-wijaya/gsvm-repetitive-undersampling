# Insurance Lapse Prediction
### Tackling Highly Imbalanced Data with Machine Learning

![Python](https://img.shields.io/badge/Python-3.7-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-0.21.3-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-0.90-green)

---

## Overview

Insurance policy lapse — when a policyholder stops paying premiums — is one of the most significant underwriting risks an insurer faces, accounting for approximately 50% of life underwriting risk under Solvency II (EIOPA QIS5, 2011).

The challenge: lapsed policies represent less than 7% of the dataset, creating a severe 15:1 class imbalance. Standard classification models trained on this data predict almost everything as "no lapse", missing 89% of at-risk policyholders. This project builds and compares multiple approaches to solve that problem.

---

## Repository Structure

```
├── README.md
├── insurance_lapse_EDA.ipynb                    # Exploratory data analysis
├── insurance_lapse_ML.ipynb                     # Model building and evaluation
└── Portfolio_Insurance_Lapse_Prediction.docx    # Full portfolio write-up (non-technical)
```

---

## Dataset

**Source:** [Kaggle — Health Insurance Lapse Dataset](https://www.kaggle.com/datasets/itssuru/health-insurance-premium-of-customers) (Itssuru, 2020)

- 76,855 health insurance policies (post-cleaning) from an Indian insurer
- Lapse rate: ~6.2% (4,780 lapsed vs. 72,075 active)
- 15 features after preprocessing

| Feature Category | Variables |
|---|---|
| Financial behaviour | Payment method, late payment frequency (3–6, 6–12, 12+ months) |
| Policyholder profile | Income, age, underwriting score, sourcing channel, residential area |
| Policy history | Number of premiums paid, premium amount |

---

## Approach

Three SVM-based methods were built and compared, each with a different strategy for handling class imbalance:

| Method | Strategy |
|---|---|
| **SVM** | Baseline — no imbalance handling |
| **SVM-RANDU** | Random undersampling to balance classes |
| **GSVM-RU** | Granular repetitive undersampling guided by support vectors — main method |

XGBoost with random undersampling was included as a tree-based benchmark.

All models tuned via **GridSearchCV with 3-fold cross-validation** across 144 parameter combinations (C, gamma, kernel). Evaluated across four train-test splits: 90:10, 80:20, 70:30, 60:40.

---

## Results

| Metric (test set) | SVM baseline | SVM-RANDU | GSVM-RU | XGBoost-RANDU |
|---|---|---|---|---|
| ROC-AUC | 52.66% | 76.73% | 75.58% | 76.94% |
| G-mean | 32.59% | 76.73% | 75.54% | 76.94% |
| F1 score | 91.57% | 76.75% | **83.36%** | 76.94% |
| Precision | 92% | 77% | **93%** | 77% |
| Specificity | 11% | 77% | 73% | 77% |

**Key finding:** SVM-RANDU and XGBoost-RANDU achieve the best minority-class detection (ROC-AUC, G-mean, specificity). GSVM-RU offers the best overall trade-off — nearly matching RANDU on minority-class detection while achieving higher F1 (83.36%) and precision (93%), with lower information loss due to its support-vector-guided undersampling approach.

---

## Key EDA Finding

Contrary to expectation, most demographic and financial variables showed no meaningful separation between lapsed and active policyholders. The strongest signal came from **payment behaviour**:

- Policyholders paying 100% in cash with no late payment history were the **highest-lapse group** — lapse appears driven by deliberate choice, not financial stress
- Credit card payers showed consistently lower lapse rates
- Most lapses occurred at ages 45–53 after 7–13 premium payments — pointing to mid-tenure as the critical intervention window

---

## How to Run

**Install dependencies**
```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn xgboost jupyter
```

**Launch notebooks**
```bash
jupyter notebook
```

Open `insurance_lapse_EDA.ipynb` first for data exploration, then `insurance_lapse_ML.ipynb` for model building and evaluation.

> **Note:** The original dataset is not included in this repository. Download it from the Kaggle link above and update the file path in the first cell of each notebook.

---

## Dependencies

| Package | Version |
|---|---|
| Python | 3.7 |
| pandas | 0.25.1 |
| numpy | 1.16.5 |
| scikit-learn | 0.21.3 |
| imbalanced-learn | 0.5.0 |
| xgboost | 0.90 |

> **Note:** This project was built in 2022 as part of undergraduate thesis work.
> Current freelance stack is PostgreSQL and Tableau.

---

## References

- Tang, Y., Zhang, Y.-Q., Chawla, N. V., & Krasser, S. (2009). SVMs Modeling for Highly Imbalanced Classification. *IEEE Transactions on Systems, Man, and Cybernetics, Part B*, 39(1), 281–288.
- Akbani, R., Kwek, S., & Japkowicz, N. (2004). Applying Support Vector Machines to Imbalanced Datasets. *European Conference on Machine Learning*, 39–50.
- EIOPA (2011). *Quantitative Impact Study 5 (QIS5)*. European Insurance and Occupational Pensions Authority.

---

*Priestha Wijaya · Data Analyst · Jakarta, Indonesia*
