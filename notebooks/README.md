# 🛡️ Real-Time Fraud Detection Engine

## 🚀 Business Context
In high-frequency transaction systems, fraud is a "needle in a haystack" problem (typically <0.2% of data). Standard accuracy metrics fail here (a model predicting "Safe" 100% of the time achieves 99.8% accuracy but catches 0 fraud).

**The Goal:** Build a robust pipeline that prioritizes **Recall** (Sensitivity) to minimize financial loss, accepting a controlled trade-off in Precision.

## 🏗️ Architecture
This project implements a modular **FraudPipeline** class designed for production integration.

* **Algorithm:** XGBoost (Extreme Gradient Boosting) for high-performance classification.
* **Data Strategy:** SMOTE (Synthetic Minority Over-sampling Technique) to handle the 492 vs 284,000 class imbalance.
* **Design Pattern:** Object-Oriented Wrapper (Ingest -> Balance -> Train -> Evaluate).

## 📊 Performance Results
Tested on the standard Credit Card Fraud dataset (284k records):

| Metric | Score | Business Impact |
| :--- | :--- | :--- |
| **Recall** | **88.8%** | **Catches ~9/10 fraud attempts (Critical Success Metric)** |
| **Accuracy** | 99.7% | Maintains overall system stability |
| **Precision** | 40.0% | Acceptable false-positive rate for 2FA verification triggers |

## 🛠️ Tech Stack
* **Core:** Python 3.10+
* **ML Engine:** XGBoost, Scikit-Learn (SMOTE)
* **Data Processing:** Pandas, NumPy