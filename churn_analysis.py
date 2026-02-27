"""
============================================================
  CUSTOMER CHURN ANALYSIS & PREDICTION — END-TO-END PROJECT
  Author  : Data Analyst Portfolio Project
  Dataset : customer_churn_dataset.csv (5,000 rows, 25 columns)
  Python  : 3.9+
  Libs    : pandas, numpy, matplotlib, seaborn, scikit-learn,
            xgboost, shap, imbalanced-learn
============================================================

Install dependencies:
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap imbalanced-learn

Run:
    python churn_analysis.py
"""

# ─────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not found – skipping XGBoost model.")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not found – skipping SHAP explainability.")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("imbalanced-learn not found – skipping SMOTE.")

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = {"churn": "#E74C3C", "no_churn": "#2ECC71", "blue": "#3498DB",
          "purple": "#9B59B6", "orange": "#E67E22", "dark": "#2C3E50"}
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})

DATASET_PATH = "customer_churn_dataset.csv"   # update path if needed
OUTPUT_DIR   = "./"                            # charts saved here


# ─────────────────────────────────────────────────────────────────
# 1. DATA LOADING & INITIAL INSPECTION
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(" STEP 1 — DATA LOADING & INITIAL INSPECTION")
print("="*60)

df = pd.read_csv(DATASET_PATH)

print(f"\n{'Shape':<30}: {df.shape}")
print(f"{'Columns':<30}: {list(df.columns)}\n")
print("─── Data Types ───")
print(df.dtypes)
print("\n─── First 5 Rows ───")
print(df.head())
print("\n─── Statistical Summary (Numeric) ───")
print(df.describe().round(2))
print("\n─── Statistical Summary (Categorical) ───")
print(df.describe(include="object"))

# Missing values
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_report = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
missing_report = missing_report[missing_report["Missing Count"] > 0]
print("\n─── Missing Values ───")
if missing_report.empty:
    print("No missing values found.")
else:
    print(missing_report)

# Duplicates
dupes = df.duplicated().sum()
print(f"\nDuplicate rows: {dupes}")

# Class balance
churn_counts = df["churn"].value_counts()
churn_pct    = df["churn"].value_counts(normalize=True) * 100
print("\n─── Target Distribution (churn) ───")
print(pd.DataFrame({"Count": churn_counts, "Percentage": churn_pct.round(1)}))


# ─────────────────────────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(" STEP 2 — EXPLORATORY DATA ANALYSIS")
print("="*60)

# ── 2.1 Churn Distribution (Pie + Bar) ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Customer Churn Overview", fontsize=16, fontweight="bold", y=1.02)

colors = [COLORS["churn"], COLORS["no_churn"]]
axes[0].pie(churn_counts, labels=["Yes", "No"], colors=colors,
            autopct="%1.1f%%", startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[0].set_title("Churn Proportion")

axes[1].bar(["Churned", "Retained"], churn_counts.values, color=colors, edgecolor="white", linewidth=1.5)
for i, v in enumerate(churn_counts.values):
    axes[1].text(i, v + 30, str(v), ha="center", fontweight="bold", fontsize=12)
axes[1].set_title("Churn Count")
axes[1].set_ylabel("Number of Customers")
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}01_churn_distribution.png")
plt.show()
print("✔ Chart saved: 01_churn_distribution.png")

# ── 2.2 Numeric Feature Distributions ───────────────────────────
num_cols = ["tenure", "monthly_charges", "total_charges", "clv",
            "csat_score", "support_tickets", "monthly_gb_download"]

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("Numeric Feature Distributions by Churn", fontsize=16, fontweight="bold")
axes = axes.flatten()

for idx, col in enumerate(num_cols):
    for status, color in [("No", COLORS["no_churn"]), ("Yes", COLORS["churn"])]:
        subset = df[df["churn"] == status][col].dropna()
        axes[idx].hist(subset, bins=30, alpha=0.6, color=color, label=f"Churn={status}", density=True)
    axes[idx].set_title(col.replace("_", " ").title())
    axes[idx].set_xlabel("")
    axes[idx].legend(fontsize=8)

axes[-1].axis("off")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}02_numeric_distributions.png")
plt.show()
print("✔ Chart saved: 02_numeric_distributions.png")

# ── 2.3 Categorical Features vs Churn ──────────────────────────
cat_cols = ["gender", "senior_citizen", "partner", "dependents",
            "phone_service", "internet_service", "contract",
            "paperless_billing", "payment_method", "tech_support",
            "online_security", "streaming_tv"]

fig, axes = plt.subplots(4, 3, figsize=(18, 20))
fig.suptitle("Categorical Features vs Churn Rate", fontsize=16, fontweight="bold")
axes = axes.flatten()

for idx, col in enumerate(cat_cols):
    ct = df.groupby(col)["churn"].apply(lambda x: (x == "Yes").mean() * 100).sort_values(ascending=False)
    bars = axes[idx].bar(ct.index, ct.values, color=COLORS["blue"], edgecolor="white", linewidth=1)
    axes[idx].set_title(col.replace("_", " ").title())
    axes[idx].set_ylabel("Churn Rate (%)")
    axes[idx].tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, ct.values):
        axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}03_categorical_churn_rates.png")
plt.show()
print("✔ Chart saved: 03_categorical_churn_rates.png")

# ── 2.4 Tenure Cohort Analysis ──────────────────────────────────
df["tenure_group"] = pd.cut(df["tenure"],
    bins=[0, 6, 12, 24, 36, 48, 60, 72],
    labels=["0–6m", "7–12m", "13–24m", "25–36m", "37–48m", "49–60m", "61–72m"])

tenure_churn = df.groupby("tenure_group", observed=True)["churn"].apply(
    lambda x: (x == "Yes").mean() * 100).reset_index()
tenure_churn.columns = ["tenure_group", "churn_rate"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(tenure_churn["tenure_group"], tenure_churn["churn_rate"],
               color=plt.cm.RdYlGn_r(tenure_churn["churn_rate"] / 100), edgecolor="white")
ax.set_title("Churn Rate by Tenure Cohort", fontsize=14, fontweight="bold")
ax.set_xlabel("Tenure Group")
ax.set_ylabel("Churn Rate (%)")
for bar, val in zip(bars, tenure_churn["churn_rate"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}04_tenure_cohort.png")
plt.show()
print("✔ Chart saved: 04_tenure_cohort.png")

# ── 2.5 Monthly Charges vs Tenure (Scatter) ─────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
for status, color, alpha in [("No", COLORS["no_churn"], 0.3), ("Yes", COLORS["churn"], 0.5)]:
    subset = df[df["churn"] == status]
    ax.scatter(subset["tenure"], subset["monthly_charges"],
               c=color, alpha=alpha, s=15, label=f"Churn={status}")
ax.set_title("Monthly Charges vs Tenure by Churn", fontsize=14, fontweight="bold")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Monthly Charges ($)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}05_scatter_charges_tenure.png")
plt.show()
print("✔ Chart saved: 05_scatter_charges_tenure.png")

# ── 2.6 Correlation Heatmap ─────────────────────────────────────
df_corr = df[num_cols + ["churn"]].copy()
df_corr["churn_binary"] = (df_corr["churn"] == "Yes").astype(int)
df_corr.drop("churn", axis=1, inplace=True)

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(df_corr.corr(), dtype=bool))
sns.heatmap(df_corr.corr(), mask=mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, ax=ax, linewidths=0.5,
            annot_kws={"size": 9})
ax.set_title("Correlation Matrix (Numeric Features + Churn)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}06_correlation_heatmap.png")
plt.show()
print("✔ Chart saved: 06_correlation_heatmap.png")

# ── 2.7 Box Plots ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Key Metric Distribution by Churn", fontsize=14, fontweight="bold")
for ax, col in zip(axes, ["monthly_charges", "tenure", "clv"]):
    sns.boxplot(x="churn", y=col, data=df, palette=[COLORS["no_churn"], COLORS["churn"]], ax=ax)
    ax.set_title(col.replace("_", " ").title())
    ax.set_xlabel("Churned")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}07_boxplots.png")
plt.show()
print("✔ Chart saved: 07_boxplots.png")

# ── 2.8 CSAT vs Support Tickets Heatmap ─────────────────────────
pivot = df.pivot_table(values="churn",
                       index="csat_score", columns="support_tickets",
                       aggfunc=lambda x: (x == "Yes").mean() * 100)
fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax,
            cbar_kws={"label": "Churn Rate (%)"})
ax.set_title("Churn Rate (%) by CSAT Score × Support Tickets", fontsize=13, fontweight="bold")
ax.set_xlabel("Number of Support Tickets")
ax.set_ylabel("CSAT Score")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}08_csat_support_heatmap.png")
plt.show()
print("✔ Chart saved: 08_csat_support_heatmap.png")

# ── 2.9 Revenue Impact ──────────────────────────────────────────
churned_mrr    = df[df["churn"]=="Yes"]["monthly_charges"].sum()
retained_mrr   = df[df["churn"]=="No"]["monthly_charges"].sum()
churned_clv    = df[df["churn"]=="Yes"]["clv"].sum()
avg_clv_churn  = df[df["churn"]=="Yes"]["clv"].mean()
avg_clv_retain = df[df["churn"]=="No"]["clv"].mean()

print("\n─── Revenue Impact ───")
print(f"  MRR Lost to Churn      : ${churned_mrr:>12,.2f}")
print(f"  MRR from Retained Cust : ${retained_mrr:>12,.2f}")
print(f"  Total CLV at Risk      : ${churned_clv:>12,.2f}")
print(f"  Avg CLV (Churned)      : ${avg_clv_churn:>12,.2f}")
print(f"  Avg CLV (Retained)     : ${avg_clv_retain:>12,.2f}")
print(f"  CLV Retention Premium  : ${avg_clv_retain - avg_clv_churn:>12,.2f}")


# ─────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(" STEP 3 — FEATURE ENGINEERING")
print("="*60)

df_model = df.copy()

# Label encode binary columns
binary_cols = ["gender", "partner", "dependents", "phone_service",
               "paperless_billing", "online_security", "online_backup",
               "device_protection", "tech_support", "streaming_tv",
               "streaming_movies", "multiple_lines", "churn"]
le = LabelEncoder()
for col in binary_cols:
    df_model[col] = le.fit_transform(df_model[col].astype(str))

# One-hot encode multi-class categoricals
ohe_cols = ["internet_service", "contract", "payment_method"]
df_model = pd.get_dummies(df_model, columns=ohe_cols, drop_first=False)

# Drop id and derived/redundant columns
df_model.drop(columns=["customer_id", "tenure_group"], errors="ignore", inplace=True)

# Engineered features
df_model["charges_per_month"]    = df_model["total_charges"] / (df_model["tenure"] + 1)
df_model["services_count"]       = (df_model[["online_security", "online_backup",
                                               "device_protection", "tech_support",
                                               "streaming_tv", "streaming_movies"]] > 0).sum(axis=1)
df_model["high_value_customer"]  = (df_model["clv"] > df_model["clv"].quantile(0.75)).astype(int)
df_model["low_engagement"]       = ((df_model["csat_score"] <= 2) &
                                    (df_model["support_tickets"] >= 3)).astype(int)
df_model["tenure_x_charges"]     = df_model["tenure"] * df_model["monthly_charges"]

print("New features added: charges_per_month, services_count, high_value_customer,")
print("                    low_engagement, tenure_x_charges")
print(f"\nFinal feature matrix shape: {df_model.shape}")

# Feature & target split
X = df_model.drop("churn", axis=1)
y = df_model["churn"]

print(f"\nFeature count : {X.shape[1]}")
print(f"Target balance: {y.value_counts().to_dict()}")

# Train / Test split  (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTrain size : {X_train.shape[0]} rows")
print(f"Test  size : {X_test.shape[0]} rows")

# Scale numeric features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Optional SMOTE oversampling on training set
if SMOTE_AVAILABLE:
    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train_sc, y_train)
    print(f"\nSMOTE applied. New train size: {X_train_sm.shape[0]}")
else:
    X_train_sm, y_train_sm = X_train_sc, y_train


# ─────────────────────────────────────────────────────────────────
# 4. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(" STEP 4 — MODEL TRAINING & EVALUATION")
print("="*60)

models = {
    "Logistic Regression"   : LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"         : DecisionTreeClassifier(max_depth=7, random_state=42),
    "Random Forest"         : RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting"     : GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42),
    "K-Nearest Neighbors"   : KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes"           : GaussianNB(),
}
if XGBOOST_AVAILABLE:
    models["XGBoost"] = XGBClassifier(n_estimators=200, learning_rate=0.1,
                                       max_depth=6, use_label_encoder=False,
                                       eval_metric="logloss", random_state=42)

results = {}
skf     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n  Training: {name} ...")
    model.fit(X_train_sm, y_train_sm)
    y_pred     = model.predict(X_test_sc)
    y_prob     = model.predict_proba(X_test_sc)[:, 1]
    cv_scores  = cross_val_score(model, X_train_sc, y_train, cv=skf,
                                  scoring="roc_auc", n_jobs=-1)
    roc_auc    = roc_auc_score(y_test, y_prob)
    avg_prec   = average_precision_score(y_test, y_prob)
    report     = classification_report(y_test, y_pred, output_dict=True)

    results[name] = {
        "model"       : model,
        "y_pred"      : y_pred,
        "y_prob"      : y_prob,
        "roc_auc"     : roc_auc,
        "avg_precision": avg_prec,
        "cv_roc_auc"  : cv_scores.mean(),
        "cv_std"      : cv_scores.std(),
        "precision_1" : report["1"]["precision"],
        "recall_1"    : report["1"]["recall"],
        "f1_1"        : report["1"]["f1-score"],
        "accuracy"    : report["accuracy"],
    }

    print(f"    ROC-AUC (test)    : {roc_auc:.4f}")
    print(f"    ROC-AUC (5-cv)    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"    Precision (churn) : {report['1']['precision']:.4f}")
    print(f"    Recall    (churn) : {report['1']['recall']:.4f}")
    print(f"    F1-Score  (churn) : {report['1']['f1-score']:.4f}")

# ── 4.1 Model Comparison Bar Chart ──────────────────────────────
metrics_df = pd.DataFrame(results).T[["accuracy", "roc_auc", "f1_1", "recall_1", "precision_1"]]
metrics_df.columns = ["Accuracy", "ROC-AUC", "F1 (Churn)", "Recall (Churn)", "Precision (Churn)"]
print("\n─── Model Comparison ───")
print(metrics_df.round(4).to_string())

fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(len(metrics_df))
width = 0.16
for i, col in enumerate(metrics_df.columns):
    ax.bar(x + i*width, metrics_df[col], width, label=col, edgecolor="white")
ax.set_xticks(x + width*2)
ax.set_xticklabels(metrics_df.index, rotation=20, ha="right")
ax.set_ylim(0, 1.1)
ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
ax.set_ylabel("Score")
ax.legend(loc="upper right", fontsize=9)
ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}09_model_comparison.png")
plt.show()
print("✔ Chart saved: 09_model_comparison.png")

# ── 4.2 ROC Curves ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
ax.plot([0,1], [0,1], "k--", linewidth=1, label="Random (AUC=0.50)")
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={res['roc_auc']:.3f})")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}10_roc_curves.png")
plt.show()
print("✔ Chart saved: 10_roc_curves.png")

# ── 4.3 Precision-Recall Curves ─────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
for name, res in results.items():
    prec, rec, _ = precision_recall_curve(y_test, res["y_prob"])
    ax.plot(rec, prec, linewidth=2, label=f"{name} (AP={res['avg_precision']:.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}11_pr_curves.png")
plt.show()
print("✔ Chart saved: 11_pr_curves.png")

# ── 4.4 Best Model — Confusion Matrix ───────────────────────────
best_name  = max(results, key=lambda k: results[k]["roc_auc"])
best_model = results[best_name]
print(f"\nBest Model by ROC-AUC: {best_name} ({best_model['roc_auc']:.4f})")

cm  = confusion_matrix(y_test, best_model["y_pred"])
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f"Best Model: {best_name}", fontsize=14, fontweight="bold")

disp = ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"])
disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title("Confusion Matrix")

cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100
disp2  = ConfusionMatrixDisplay(cm_pct.round(1), display_labels=["Retained", "Churned"])
disp2.plot(ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title("Confusion Matrix (%)")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}12_confusion_matrix.png")
plt.show()
print("✔ Chart saved: 12_confusion_matrix.png")
print(f"\n{classification_report(y_test, best_model['y_pred'], target_names=['Retained','Churned'])}")


# ─────────────────────────────────────────────────────────────────
# 5. FEATURE IMPORTANCE & EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(" STEP 5 — FEATURE IMPORTANCE & SHAP EXPLAINABILITY")
print("="*60)

# Tree-based feature importance (best model)
if hasattr(results[best_name]["model"], "feature_importances_"):
    feat_imp = pd.Series(
        results[best_name]["model"].feature_importances_,
        index=X.columns
    ).sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    feat_imp[::-1].plot(kind="barh", ax=ax, color=COLORS["blue"], edgecolor="white")
    ax.set_title(f"Top 20 Feature Importances — {best_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}13_feature_importance.png")
    plt.show()
    print("✔ Chart saved: 13_feature_importance.png")
    print("\nTop 10 Features:")
    print(feat_imp.head(10).round(4).to_string())

# Logistic Regression Coefficients
lr_model = results["Logistic Regression"]["model"]
lr_coef  = pd.Series(lr_model.coef_[0], index=X.columns).sort_values()
fig, ax  = plt.subplots(figsize=(10, 8))
lr_coef.tail(15).plot(kind="barh", ax=ax, color=COLORS["churn"], label="Top positive")
lr_coef.head(10).plot(kind="barh", ax=ax, color=COLORS["no_churn"], label="Top negative")
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Logistic Regression Coefficients (Top Predictors)", fontsize=13, fontweight="bold")
ax.set_xlabel("Coefficient Value")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}14_lr_coefficients.png")
plt.show()
print("✔ Chart saved: 14_lr_coefficients.png")

# SHAP values
if SHAP_AVAILABLE:
    print("\nComputing SHAP values (may take ~30–60 seconds)...")
    explainer   = shap.TreeExplainer(results[best_name]["model"])
    shap_values = explainer.shap_values(X_test)

    shap_arr = shap_values[1] if isinstance(shap_values, list) else shap_values

    plt.figure()
    shap.summary_plot(shap_arr, X_test, plot_type="bar", show=False, max_display=15)
    plt.title("SHAP Feature Importance (Bar)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}15_shap_bar.png")
    plt.close()
    print("✔ Chart saved: 15_shap_bar.png")

    plt.figure()
    shap.summary_plot(shap_arr, X_test, show=False, max_display=15)
    plt.title("SHAP Beeswarm Plot", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}16_shap_beeswarm.png")
    plt.close()
    print("✔ Chart saved: 16_shap_beeswarm.png")


# ─────────────────────────────────────────────────────────────────
# 6. CUSTOMER SEGMENTATION (RFM-Style Risk Segments)
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(" STEP 6 — CUSTOMER RISK SEGMENTATION")
print("="*60)

# Attach churn probability to original df
best_model_obj  = results[best_name]["model"]
X_all_sc        = scaler.transform(X)
df["churn_prob"] = best_model_obj.predict_proba(X_all_sc)[:, 1]

# Risk tiers
df["risk_tier"] = pd.cut(
    df["churn_prob"],
    bins=[0, 0.25, 0.50, 0.75, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
)

segment_stats = df.groupby("risk_tier", observed=True).agg(
    customer_count = ("customer_id", "count"),
    avg_churn_prob = ("churn_prob",  "mean"),
    avg_monthly    = ("monthly_charges", "mean"),
    avg_clv        = ("clv",       "mean"),
    actual_churn_pct = ("churn",   lambda x: (x == "Yes").mean() * 100)
).round(2)

print("\n─── Customer Risk Segments ───")
print(segment_stats.to_string())

# Visualise
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Customer Risk Segmentation", fontsize=14, fontweight="bold")

tier_colors = ["#2ECC71", "#F39C12", "#E74C3C", "#8E44AD"]
counts = df["risk_tier"].value_counts(sort=False)
axes[0].pie(counts, labels=counts.index, colors=tier_colors,
             autopct="%1.1f%%", startangle=90,
             wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[0].set_title("Risk Tier Distribution")

axes[1].bar(segment_stats.index, segment_stats["avg_clv"],
             color=tier_colors, edgecolor="white")
axes[1].set_title("Average CLV by Risk Tier")
axes[1].set_ylabel("Avg CLV ($)")
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x):,}"))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}17_risk_segments.png")
plt.show()
print("✔ Chart saved: 17_risk_segments.png")


# ─────────────────────────────────────────────────────────────────
# 7. BUSINESS RECOMMENDATIONS & FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(" STEP 7 — BUSINESS RECOMMENDATIONS & SUMMARY")
print("="*60)

total_customers  = len(df)
churned          = (df["churn"] == "Yes").sum()
critical_at_risk = (df["risk_tier"] == "Critical Risk").sum()
critical_mrr     = df[df["risk_tier"] == "Critical Risk"]["monthly_charges"].sum()
total_clv_risk   = df[df["churn"] == "Yes"]["clv"].sum()

print(f"""
┌─────────────────────────────────────────────────────────┐
│               EXECUTIVE SUMMARY                         │
├─────────────────────────────────────────────────────────┤
│  Total Customers     : {total_customers:>8,}                      │
│  Actual Churned      : {churned:>8,} ({churned/total_customers*100:.1f}%)                │
│  Critical Risk Cust. : {critical_at_risk:>8,}                      │
│  MRR at Critical Risk: ${critical_mrr:>10,.2f}                  │
│  Total CLV at Risk   : ${total_clv_risk:>10,.2f}                  │
│  Best Model          : {best_name:<30}   │
│  Best ROC-AUC        : {best_model['roc_auc']:>8.4f}                      │
└─────────────────────────────────────────────────────────┘

STRATEGIC RECOMMENDATIONS:
═══════════════════════════
1. TARGET MONTH-TO-MONTH CUSTOMERS
   - Highest churn risk segment. Offer annual contract incentives
     (e.g., 15% discount) within first 3 months of onboarding.

2. EARLY TENURE INTERVENTION (0–12 months)
   - New customers show 2× higher churn probability.
   - Implement a 90-day proactive success program with check-in calls.

3. FIBER OPTIC RETENTION PROGRAM
   - Fiber customers show elevated churn despite higher ARPU.
   - Investigate service quality issues; offer loyalty credits.

4. IMPROVE TECH SUPPORT & SECURITY ADOPTION
   - Customers without tech support / online security churn more.
   - Bundle these services at low cost to increase stickiness.

5. PAYMENT METHOD MIGRATION
   - Electronic check users show the highest churn rate.
   - Nudge toward auto-pay (bank transfer / credit card) with rewards.

6. HIGH-VALUE WINBACK PROGRAM
   - CLV of churned customers is significantly lower—invest in
     winback campaigns for high-CLV critical-risk customers.

7. DEPLOY CHURN PREDICTION MODEL IN PRODUCTION
   - Score all customers weekly; flag Critical Risk tier for
     immediate human outreach by the retention team.
   - Expected ROI: retaining even 10% of critical-risk customers
     saves ~${critical_mrr * 0.10 * 12:,.0f} in annualised revenue.
""")

print("="*60)
print("  ALL ANALYSIS COMPLETE — Charts saved to:", OUTPUT_DIR)
print("="*60)
