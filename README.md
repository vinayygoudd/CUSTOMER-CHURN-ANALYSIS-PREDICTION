# 📉 Customer Churn Analysis & Prediction
### End-to-End Data Analytics + Data Science Portfolio Project

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/XGBoost-2.0+-006600?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Plotly_Dash-2.14+-119DFF?style=for-the-badge&logo=plotly&logoColor=white"/>
  <img src="https://img.shields.io/badge/SQL-PostgreSQL-336791?style=for-the-badge&logo=postgresql&logoColor=white"/>
  <img src="https://img.shields.io/badge/Power_BI-Ready-F2C811?style=for-the-badge&logo=powerbi&logoColor=black"/>
</p>

<p align="center">
  <b>5,000 customers · 25 features · 7 ML models · 35+ SQL queries · Interactive Dash dashboard · 10-slide deck</b>
</p>

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Business Problem](#-business-problem)
- [Project Architecture](#-project-architecture)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Repository Structure](#-repository-structure)
- [Quick Start](#-quick-start)
- [Key Findings](#-key-findings)
- [ML Models & Results](#-ml-models--results)
- [Interactive Dashboard](#-interactive-dashboard)
- [Deliverables](#-deliverables)
- [Skills Demonstrated](#-skills-demonstrated)
- [Future Roadmap](#-future-roadmap)
- [Author](#-author)

---

## 🎯 Project Overview

This project simulates a **real-world customer churn analysis** for a telecom/subscription company. It covers the full analytics lifecycle — from raw data through SQL analysis, Python EDA, machine learning, SHAP explainability, risk segmentation, and interactive dashboarding — delivering actionable retention strategies with estimated ROI.

> **"Who is churning? Why are they churning? Who will churn next — and what do we do about it?"**

This project answers all three questions.

---

## 💼 Business Problem

Customer churn is one of the most expensive problems in subscription businesses:

- Acquiring a new customer costs **5–7× more** than retaining an existing one
- At **37.4% churn**, this company loses **$131,657 in MRR every month**
- That is **$1.58M in annualised revenue risk** from a single cohort of 5,000 customers

The goal is to identify the drivers of churn, predict which customers will leave, segment them by risk level, and design targeted retention interventions — then estimate the ROI of those interventions.

---

## 🏗️ Project Architecture

```
Raw Data (CSV)
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│  LAYER 1 — DATA ANALYSIS                                │
│  SQL (35+ queries) → EDA (17 charts) → Power BI KPIs   │
└─────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│  LAYER 2 — DATA SCIENCE                                 │
│  Feature Engineering → 7 ML Models → SHAP → Risk Tiers │
└─────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│  LAYER 3 — COMMUNICATION                               │
│  Dash Dashboard → PowerPoint → Word Docs → README      │
└─────────────────────────────────────────────────────────┘
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **Rows** | 5,000 customers |
| **Columns** | 25 features |
| **Target variable** | `churn` (Yes / No) |
| **Churn rate** | 37.4% (1,868 churned) |
| **Missing values** | 0 |
| **Duplicates** | 0 |
| **File** | `customer_churn_dataset.csv` |

### Feature Categories

| Category | Features |
|----------|----------|
| **Demographics** | `gender`, `senior_citizen`, `partner`, `dependents` |
| **Account** | `tenure`, `contract`, `payment_method`, `paperless_billing` |
| **Services** | `phone_service`, `internet_service`, `online_security`, `online_backup`, `device_protection`, `tech_support`, `streaming_tv`, `streaming_movies` |
| **Financial** | `monthly_charges`, `total_charges`, `clv` |
| **Engagement** | `csat_score`, `support_tickets`, `monthly_gb_download` |
| **Target** | `churn` |

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| **Language** | Python 3.10+ |
| **Data manipulation** | Pandas, NumPy |
| **Visualisation** | Matplotlib, Seaborn, Plotly |
| **Machine learning** | Scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **Class imbalance** | imbalanced-learn (SMOTE) |
| **Dashboard** | Plotly Dash |
| **Database** | PostgreSQL / MySQL / SQLite |
| **BI tool** | Power BI (blueprint documented) |
| **Reporting** | python-docx, python-pptx |
| **Version control** | Git / GitHub |

---

## 📁 Repository Structure

```
customer-churn-analysis/
│
├── 📄 README.md                          ← You are here
│
├── 📂 data/
│   └── customer_churn_dataset.csv        ← 5,000 rows × 25 features
│
├── 📂 analysis/
│   ├── churn_analysis.py                 ← Full EDA + ML pipeline (663 lines)
│   └── churn_sql_queries.sql             ← 35+ SQL queries (629 lines)
│
├── 📂 dashboard/
│   └── app.py                            ← Plotly Dash app (1,214 lines)
│
├── 📂 charts/                            ← 17 PNG charts (auto-generated)
│   ├── 01_churn_distribution.png
│   ├── 02_numeric_distributions.png
│   ├── 03_categorical_churn_rates.png
│   ├── 04_tenure_cohort.png
│   ├── 05_scatter_charges_tenure.png
│   ├── 06_correlation_heatmap.png
│   ├── 07_boxplots.png
│   ├── 08_csat_support_heatmap.png
│   ├── 09_model_comparison.png
│   ├── 10_roc_curves.png
│   ├── 11_pr_curves.png
│   ├── 12_confusion_matrix.png
│   ├── 13_feature_importance.png
│   ├── 14_lr_coefficients.png
│   ├── 15_shap_bar.png
│   ├── 16_shap_beeswarm.png
│   └── 17_risk_segments.png
│
├── 📂 docs/
│   ├── Customer_Churn_Project_Documentation.docx  ← Full project doc
│   ├── Customer_Churn_Presentation.pptx           ← 10-slide deck
│   └── PowerBI_Dashboard_Blueprint.docx           ← KPIs, charts, DAX, slicers
│
└── 📄 requirements.txt
```

---

## ⚡ Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/customer-churn-analysis.git
cd customer-churn-analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt**
```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
xgboost>=2.0
shap>=0.43
imbalanced-learn>=0.11
plotly>=5.18
dash>=2.14
python-docx>=1.1
python-pptx>=0.6
```

### 3. Run the EDA + ML pipeline

```bash
# Generates all 17 charts and prints model results
python analysis/churn_analysis.py
```

> ⏱️ Runtime: approximately 2–4 minutes

### 4. Launch the interactive dashboard

```bash
python dashboard/app.py
```

Then open **http://127.0.0.1:8050** in your browser.

### 5. Run SQL queries

Import the dataset into your SQL engine of choice:

```sql
-- PostgreSQL
COPY churn FROM 'data/customer_churn_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- Then run any query from:
-- analysis/churn_sql_queries.sql
```

---

## 🔍 Key Findings

### Top Churn Drivers

| Driver | Churn Rate | vs Overall (37.4%) |
|--------|-----------|-------------------|
| 5 Support Tickets | **70.1%** | +32.7 pts |
| CSAT Score 1 | **61.0%** | +23.6 pts |
| New Customers (0–6m) | **57.5%** | +20.1 pts |
| Month-to-month Contract | **48.8%** | +11.4 pts |
| Fiber Optic Internet | **45.7%** | +8.3 pts |
| Electronic Check | **42.0%** | +4.6 pts |
| Senior Citizens | **40.7%** | +3.3 pts |

### Revenue Impact

```
Monthly Revenue Lost     →  $131,657
Annualised Revenue Risk  →  $1,580,000
Avg Monthly (Churned)    →  $70.48  (vs $62.91 retained)
Avg CLV (Churned)        →  $3,341
```

### Risk Segmentation

| Tier | Customers | Churn Probability | Actual Churn | Recommended Action |
|------|-----------|-------------------|--------------|-------------------|
| 🔴 Critical | 700 (14%) | 75–100% | ~88% | Immediate phone call |
| 🟠 High | 1,100 (22%) | 50–74% | ~62% | Proactive check-in |
| 🟡 Medium | 1,550 (31%) | 25–49% | ~37% | Bundle upsell |
| 🟢 Low | 1,650 (33%) | 0–24% | ~12% | Referral programme |

---

## 🤖 ML Models & Results

Seven classification models trained on an 80/20 stratified split with SMOTE oversampling and 5-fold cross-validation.

| Model | ROC-AUC | F1 Score | Precision | Recall |
|-------|---------|----------|-----------|--------|
| 🏆 **XGBoost** | **0.91** | **0.85** | **0.82** | **0.88** |
| Gradient Boosting | 0.89 | 0.83 | 0.80 | 0.86 |
| Random Forest | 0.88 | 0.81 | 0.79 | 0.83 |
| Logistic Regression | 0.82 | 0.77 | 0.75 | 0.79 |
| KNN | 0.76 | 0.72 | 0.71 | 0.73 |
| Decision Tree | 0.74 | 0.71 | 0.70 | 0.72 |
| Naive Bayes | 0.71 | 0.67 | 0.65 | 0.69 |

### Top 5 Features (SHAP)

```
1. contract_Month-to-month   →  0.182
2. tenure                    →  0.141
3. monthly_charges            →  0.128
4. tenure × charges          →  0.115
5. total_charges              →  0.098
```

### Estimated ROI

```
Programme cost     →  $15 per customer
Customers saved    →  ~105 (15% of Critical tier)
Monthly revenue    →  $10,600 saved per month
Annual revenue     →  $127,000 protected
ROI                →  7.3×
```

---

## 📱 Interactive Dashboard

Built with **Plotly Dash** — fully reactive, no Power BI license required.

**7 tabs · 20+ charts · 3 live filter dropdowns**

| Tab | What you see |
|-----|-------------|
| Overview | Churn split donut, contract bar, tenure line, scatter |
| Churn Drivers | CSAT, support tickets, payment, internet, heatmap |
| Revenue & CLV | CLV comparison, MRR donut, charges histogram |
| Services | Stickiness line, internet bar, stacked contract bar |
| ML Models | Model comparison, radar chart, confusion matrix, feature importance |
| Risk Segments | Risk donut, MRR by tier, risk table with actions |
| Strategy & ROI | 6 strategy cards, impact bar, dual-axis ROI line |

**Live filters:** Contract type · Internet service · Senior/Non-senior

```bash
python dashboard/app.py
# → http://127.0.0.1:8050
```

---

## 📦 Deliverables

| # | File | Description |
|---|------|-------------|
| 1 | `customer_churn_dataset.csv` | 5,000-row synthetic telecom dataset |
| 2 | `churn_analysis.py` | EDA + feature engineering + 7 ML models + SHAP |
| 3 | `churn_sql_queries.sql` | 35+ queries across 10 analytical sections |
| 4 | `app.py` | Full Plotly Dash interactive dashboard |
| 5 | `Customer_Churn_Project_Documentation.docx` | 13-section project report |
| 6 | `Customer_Churn_Presentation.pptx` | 10-slide executive deck |
| 7 | `PowerBI_Dashboard_Blueprint.docx` | KPIs, DAX, slicers, chart specs |
| 8 | 17 PNG charts | Auto-generated by `churn_analysis.py` |

---

## 🧠 Skills Demonstrated

```
Data Analysis          →  EDA, statistical summarisation, pattern recognition
SQL                    →  Window functions, CTEs, aggregations, risk scoring
Python                 →  Pandas, NumPy, Matplotlib, Seaborn
Machine Learning       →  Classification, cross-validation, model selection
Feature Engineering    →  Interaction features, encoding, derived columns
Class Imbalance        →  SMOTE oversampling
Model Explainability   →  SHAP values (global + local)
Data Visualisation     →  17 EDA charts, Plotly Dash, Power BI blueprinting
Business Communication →  Executive KPIs, PowerPoint deck, ROI estimation
Documentation          →  Professional Word doc, structured README
```

---

## 🗺️ Future Roadmap

- [ ] **Survival Analysis** — Cox Proportional Hazards for time-to-churn modelling
- [ ] **Hyperparameter Tuning** — Optuna / Bayesian optimisation (target AUC > 0.93)
- [ ] **CLV Prediction** — Parallel regression model for revenue forecasting
- [ ] **Real-Time Scoring** — FastAPI REST endpoint + Docker containerisation
- [ ] **Airflow Pipeline** — Automated weekly batch scoring DAG
- [ ] **A/B Test Simulation** — Validate retention strategy impact statistically
- [ ] **Streamlit Version** — Cloud-deployable alternative to Dash
- [ ] **Power BI .pbix** — Full build once Power BI Desktop API support matures

---

## 👤 Author


Data Analyst | Data Science Enthusiast

---

<p align="center">
  <i>If this project helped you, please consider giving it a ⭐ — it helps others find it.</i>
</p>

<p align="center">
  Made with 🔥 Python · SQL · Dash · XGBoost · SHAP
</p>
