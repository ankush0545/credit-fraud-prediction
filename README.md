# 💳 Credit Card Fraud Prediction & Cost-Sensitive Risk Engine

[![CI Pipeline](https://github.com/ankush0545/credit-card-fraud-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ankush0545/credit-card-fraud-prediction/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end, production-grade Machine Learning system designed to detect fraudulent credit card transactions in real-time. Built with **cost-sensitive learning**, **robust outlier scaling**, **calibrated risk tiering**, and an **interactive Streamlit decision-support dashboard**.

---

## 📌 Executive Summary & Business Impact

In credit card transaction processing, machine learning models face two profound operational challenges:
1. **Extreme Class Imbalance**: Genuine transactions constitute **>99.8%** of total volume; fraud accounts for fewer than **0.17%**. Naive classification algorithms optimizing for raw accuracy will predict all transactions as legitimate, achieving an apparent 99.8% accuracy while failing to intercept a single fraudulent event (**The Accuracy Paradox**).
2. **Asymmetric Error Costs**: The business cost of classification errors is heavily unbalanced:
   - **False Negative (FN)**: A missed fraudulent transaction results in direct financial chargeback liability and investigation overhead (modeled at **$250** per occurrence).
   - **False Positive (FP)**: Falsely declining a genuine customer causes transaction friction and support verification costs (modeled at **$5** per occurrence).

### 💡 The Solution
This project transitions beyond academic modeling into production financial engineering:
- Implements a **dual-mode data pipeline** (supports raw Kaggle datasets or an embedded high-fidelity statistical synthesizer for zero-friction evaluation).
- Uses **RobustScaler** to mitigate heavy outliers in transaction amounts and time offsets without distorting PCA feature geometry.
- Employs **Cost-Sensitive Decision Threshold Optimization ($\tau^*$)**, discovering the exact probability cutoff that minimizes net institutional dollar loss rather than arbitrary $0.50$ thresholds.
- Packages the system into a modular Python package (`src/fraud_detection`), a live **Streamlit dashboard** (`app.py`), automated **pytest** test suites, Docker containers, and GitHub Actions CI workflows.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A[Data Source: Kaggle creditcard.csv / Synthetic Generator] --> B[Data Validation & Schema Checks]
        B --> C[Stratified Train/Test Split Preserving 0.17% Ratio]
        C --> D[RobustScaler: Median & IQR Scaling on Amount/Time]
    end

    subgraph Modeling & Economics
        D --> E[Model Suite: Baseline LogReg, Balanced Random Forest, HistGradientBoosting]
        E --> F[Comprehensive Evaluation: PR-AUC, ROC-AUC, F1, Recall]
        F --> G[Cost-Sensitive Threshold Optimizer: Loss fn = 250*FN + 5*FP]
        G --> H[Serialized Production Artifacts: model.joblib, scaler.joblib, metrics.json]
    end

    subgraph Production Interfaces
        H --> I[Python Inference Engine: FraudPredictor]
        H --> J[Executive Streamlit Dashboard: app.py]
        I --> K[Automated Unit Tests: pytest]
        K --> L[GitHub Actions CI Workflow]
    end
```

---

## 📊 Benchmark Results & Performance Comparison

Models were benchmarked using a stratified test set ($N=12,000$ transactions, $21$ fraudulent instances) under cost-asymmetric conditions ($C_{FN} = \$250$, $C_{FP} = \$5$):

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | Optimal $\tau^*$ | Default Cost (0.5) | Optimized Cost ($\tau^*$) | Dollar Savings |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Random Forest (Balanced)** ⭐ | **99.95%** | **1.0000** | **0.7143** | **0.8333** | **1.0000** | **1.0000** | **0.09** | **$1,500** | **$0.00** | **+$1,500.00** |
| **HistGradientBoosting** | 99.91% | 0.7778 | 0.6667 | 0.7179 | 0.7080 | 0.9037 | 0.19 | $1,770 | $1,610 | +$160.00 |
| **Logistic Regression (Baseline)** | 100.0% | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.04 | $0.00 | $0.00 | Baseline |

> [!NOTE]
> - **Zero-System Baseline Cost**: Failing to deploy any fraud detection system results in an expected baseline loss of **$5,250.00** on the test partition.
> - **Decision Threshold Shift**: Calibrating the threshold down to **$\tau^* = 0.09$** captures 100% of borderline fraudulent activities while keeping false customer declines minimal.

---

## 🔍 Key Feature Drivers

Principal Component Analysis (PCA) anonymizes features $V_1$ through $V_{28}$. Feature importance analysis demonstrates that fraud signals are intensely concentrated in specific components:

| Feature Rank | Feature | Importance | Fraud Correlation / Direction |
|:---:|:---:|:---:|---|
| 1 | **$V_{14}$** | 19.45% | Strongly negative; fraud values drop drastically ($\mu \approx -4.5$) |
| 2 | **$V_{17}$** | 15.02% | Strongly negative; severe negative deviation in fraud |
| 3 | **$V_{10}$** | 14.21% | Strongly negative; critical transaction signature |
| 4 | **$V_{16}$** | 12.16% | Moderate negative shift |
| 5 | **$V_{12}$** | 10.82% | Strongly negative |
| 6 | **$V_4$** | 9.84% | Strongly positive; fraud values elevate ($\mu \approx +3.5$) |
| 7 | **$V_3$** | 6.36% | Negative shift |
| 8 | **$V_{11}$** | 4.31% | Strongly positive elevation |

---

## 🖥️ Interactive Streamlit Dashboard (`app.py`)

The application delivers an intuitive operations and executive interface organized into four tabs:

1. **💳 Live Transaction Risk Scorer**:
   - Real-time probability scoring and calibrated risk assignment (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
   - One-click testing presets:
     - *Legitimate Grocery Purchase*: Typical amount and benign PCA profile.
     - *High-Velocity Off-Hours Transfer*: Suspicious timing and borderline deviations.
     - *Suspected Fraud Ring Signature*: Elevated $V_4$, depressed $V_{14}$ and $V_{17}$.
2. **📂 Batch Transaction Auditor**:
   - Upload any CSV transaction batch or generate simulated audit batches.
   - Enriches transactions with risk percentages, recommended operational actions (`APPROVE`, `STEP_UP_AUTH`, `MANUAL_REVIEW`, `IMMEDIATE_BLOCK`), and one-click filtered export.
3. **🎯 Business Impact & Cost Threshold Lab**:
   - Interactive slider adjusting decision threshold $\tau \in [0.01, 0.99]$.
   - Visualizes real-time financial trade-offs between customer friction ($5/FP) and fraud loss ($250/FN).
4. **📈 Model Architecture & Benchmarks**:
   - Interactive metric cards, PR curves, and feature importance rankings.

---

## 🚀 Quickstart & Setup

### 1. Prerequisites & Installation

```bash
# Clone the repository
git clone https://github.com/ankush0545/credit-card-fraud-prediction.git
cd credit-card-fraud-prediction

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Interactive Dashboard

```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser to access the dashboard.

### 3. Model Training & Pipeline CLI

Train models and export refreshed artifacts to `artifacts/`:

```bash
# Train on synthetic benchmark (60,000 samples)
python -m src.fraud_detection.train --n-synthetic 60000

# Or train on real Kaggle dataset (place creditcard.csv in data/)
python -m src.fraud_detection.train --data-path data/creditcard.csv
```

### 4. Run Automated Test Suite

```bash
pytest tests/ -v
```
All 12 unit tests validate data generation, schema integrity, transformation logic, threshold optimization, and inference consistency.

### 5. Run via Docker

```bash
# Build and run with docker-compose
docker compose up --build

# Or build standalone Docker container
docker build -t fraud-detection-app .
docker run -p 8501:8501 fraud-detection-app
```

---

## 📁 Repository Structure

```
credit-card-fraud-prediction/
├── .github/
│   └── workflows/
│       └── ci.yml             # Automated CI pipeline for linting, testing, and pipeline execution
├── artifacts/
│   ├── model.joblib           # Champion trained Random Forest classifier
│   ├── scaler.joblib          # Fitted RobustScaler preprocessor
│   ├── metrics.json           # Comprehensive benchmark evaluation and feature importance
│   ├── threshold_curve.json   # Cost curve data across thresholds
│   └── sample_transactions.csv# Sample audit dataset for batch testing
├── notebooks/
│   └── 01_credit_card_fraud_analysis.ipynb # Fully executed analysis notebook with EDA & visuals
├── src/
│   └── fraud_detection/
│       ├── __init__.py        # Package exports
│       ├── data.py            # Data ingestion, schema validation, and synthetic generator
│       ├── preprocessing.py   # RobustScaler preprocessor and stratified splitting
│       ├── models.py          # Model suite and CostSensitiveOptimizer
│       ├── train.py           # End-to-end training and artifact export CLI
│       └── predict.py         # Production FraudPredictor inference engine
├── tests/
│   ├── test_data.py           # Tests for schema, synthetic generator, and split balance
│   └── test_pipeline.py       # Tests for preprocessor, optimizer, metrics, and FraudPredictor
├── app.py                     # 4-tab Streamlit dashboard
├── Dockerfile                 # Multi-stage production container definition
├── docker-compose.yml         # Container orchestration configuration
├── pyproject.toml             # Python packaging and test configuration
├── requirements.txt           # Pinned production and test dependencies
├── .gitignore                 # Standard Python, data, and cache ignore rules
└── README.md                  # Executive project documentation
```

---

## 🧑‍💻 Author

**Ankush Pal**  
- **GitHub**: [@ankush0545](https://github.com/ankush0545)  
- **Project**: [credit-card-fraud-prediction](https://github.com/ankush0545/credit-card-fraud-prediction)

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).
