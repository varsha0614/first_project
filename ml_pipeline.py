# %% [markdown]
# # Airline Passenger Satisfaction — Machine Learning Pipeline
#
# End-to-end ML pipeline structured in numbered, Jupyter-notebook-style cells (`# %%`).

# %%
# ==============================================================================
# Step 1: Import Libraries & Set Reproducibility Seed
# ==============================================================================
import os
import glob
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

# Fix random state across the pipeline so splits and models are reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print("Step 1 complete: All libraries imported successfully.")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(f"pandas={pd.__version__}, numpy={np.__version__}, seaborn={sns.__version__}")

# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
# Resolve project root relative to this script so it works regardless of cwd
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "airline_passenger_satisfaction.csv")

if os.path.exists(DEFAULT_CSV_PATH):
    dataset_path = DEFAULT_CSV_PATH
else:
    # Auto-detect any CSV in data/ or project root if filename differs
    candidates = glob.glob(os.path.join(PROJECT_ROOT, "data", "*.csv")) + glob.glob(
        os.path.join(PROJECT_ROOT, "*.csv")
    )
    if not candidates:
        raise FileNotFoundError("No CSV dataset found in data/ or project root.")
    dataset_path = candidates[0]

print(f"\nLoading dataset from: {dataset_path}")
df = pd.read_csv(dataset_path)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

print(f"\nDataset Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("\nColumn Data Types:")
print(df.dtypes)
print("\nFirst 5 Rows (head):")
print(df.head())
print("\nStep 2 complete: Dataset loaded successfully.")

# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
print("\n--- Step 3: Initial Data Exploration ---")
print("\nDataset Info:")
df.info()

print("\nStatistical Summary (.describe()):")
print(df.describe().T)

print("\nMissing Values per Column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print(f"\nExact Duplicate Rows: {df.duplicated().sum()}")

print("\nTarget Column ('Satisfaction') Value Counts & Class Balance:")
target_counts = df["Satisfaction"].value_counts()
target_pct = df["Satisfaction"].value_counts(normalize=True) * 100
for label in target_counts.index:
    print(f"  {label}: {target_counts[label]:,} ({target_pct[label]:.2f}%)")

categorical_cols = ["Gender", "Customer Type", "Type of Travel", "Class", "Satisfaction"]
print("\nUnique Values of Categorical Columns:")
for col in categorical_cols:
    print(f"  {col}: {df[col].unique().tolist()}")

rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]
print("\nZero-Value Counts ('Not Applicable') in Rating Columns:")
zero_counts = (df[rating_cols] == 0).sum()
print(zero_counts[zero_counts > 0])
print("\nStep 3 complete: Initial data exploration finished.")

# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
print("\n--- Step 4: Data Cleaning ---")
df_clean = df.copy()

# 1. Drop pure identifier column ('ID') so models cannot memorize row ordering
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("Dropped pure identifier column: 'ID'")

# 2. Drop exact duplicates if any exist
rows_before = len(df_clean)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
print(f"Removed {rows_before - len(df_clean)} duplicate rows. Remaining rows: {len(df_clean):,}")

# 3. Impute missing 'Arrival Delay' values with the median.
# Justification: Arrival Delay is heavily right-skewed (median=0.0, mean=15.09, max=1584.0).
# Median imputation is robust to extreme flight-delay outliers and preserves typical on-time flights.
arrival_median = df_clean["Arrival Delay"].median()
missing_arrival = df_clean["Arrival Delay"].isnull().sum()
df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_median)
print(f"Imputed {missing_arrival} missing 'Arrival Delay' values with median = {arrival_median:.1f}")

# 4. Handling zeros in 0-5 service-rating columns:
# In this survey, 0 means 'Not Applicable' (e.g., no Wi-Fi on aircraft, no online boarding used).
# Justification: We retain 0 as its own valid numeric level rather than dropping ~10k+ rows or
# imputing with the mean/median, because 'Not Applicable' carries distinct signal (tree models
# isolate <= 0.5 directly, and keeping 0-5 aligns 1:1 with the inference API and UI sliders).
print(f"Verified remaining missing values across all columns: {df_clean.isnull().sum().sum()}")
print(f"Cleaned dataset shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns")
print("Step 4 complete: Data cleaning finished.")

# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
print("\n--- Step 5: Exploratory Data Analysis ---")
EDA_DIR = os.path.join(PROJECT_ROOT, "eda_charts")
os.makedirs(EDA_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# Helper binary target for computing satisfaction rates in EDA plots
df_eda = df_clean.copy()
df_eda["Satisfied_Flag"] = (df_eda["Satisfaction"] == "Satisfied").astype(int)

# 5.1 Target count plot
fig, ax = plt.subplots(figsize=(7, 5))
order_target = ["Neutral or Dissatisfied", "Satisfied"]
sns.countplot(data=df_eda, x="Satisfaction", order=order_target, hue="Satisfaction",
              palette=["#e05d44", "#2ea44f"], legend=False, ax=ax)
for p in ax.patches:
    count = int(p.get_height())
    pct = 100 * count / len(df_eda)
    ax.annotate(f"{count:,}\n({pct:.1f}%)",
                (p.get_x() + p.get_width() / 2.0, p.get_height()),
                ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("Passenger Satisfaction Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Passenger Count")
ax.set_ylim(0, df_eda["Satisfaction"].value_counts().max() * 1.15)
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "01_target_distribution.png"), dpi=150)
plt.close()

# 5.2 Satisfaction rate broken down by Class, Type of Travel, Customer Type, and Gender
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col in zip(axes.flat, cat_features):
    rates = df_eda.groupby(col)["Satisfied_Flag"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=rates.index, y=rates.values, hue=rates.index, palette="viridis", legend=False, ax=ax)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}%",
                    (p.get_x() + p.get_width() / 2.0, p.get_height()),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_xlabel(col)
    ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "02_satisfaction_by_categories.png"), dpi=150)
plt.close()

# Print categorical satisfaction rates to console
for col in cat_features:
    rates = df_eda.groupby(col)["Satisfied_Flag"].mean().sort_values(ascending=False) * 100
    summary = ", ".join([f"{k}: {v:.1f}%" for k, v in rates.items()])
    print(f"  Satisfaction rate by {col} -> {summary}")

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(data=df_eda, x="Age", hue="Satisfaction", kde=True, bins=30,
             palette={"Neutral or Dissatisfied": "#e05d44", "Satisfied": "#2ea44f"},
             alpha=0.45, ax=axes[0])
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Age (years)")

sns.histplot(data=df_eda, x="Flight Distance", hue="Satisfaction", kde=True, bins=35,
             palette={"Neutral or Dissatisfied": "#e05d44", "Satisfied": "#2ea44f"},
             alpha=0.45, ax=axes[1])
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Flight Distance (miles)")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "03_age_and_distance_distributions.png"), dpi=150)
plt.close()

# 5.4 Correlation heatmap of all numeric features (including binary Satisfaction flag)
numeric_cols = df_eda.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df_eda[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            linewidths=0.4, annot_kws={"size": 8}, ax=ax)
ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "04_correlation_heatmap.png"), dpi=150)
plt.close()

# 5.5 Bar plots showing average satisfaction rate vs each of the 0-5 service-rating columns
fig, axes = plt.subplots(4, 4, figsize=(18, 16))
for ax, col in zip(axes.flat, rating_cols):
    rating_rates = df_eda.groupby(col)["Satisfied_Flag"].mean() * 100
    sns.barplot(x=rating_rates.index.astype(str), y=rating_rates.values,
                hue=rating_rates.index.astype(str), palette="Blues_d", legend=False, ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)
# Hide the 2 unused subplot slots in the 4x4 grid (14 rating columns)
for idx in range(len(rating_cols), 16):
    axes.flat[idx].axis("off")
fig.suptitle("Average Satisfaction Rate (%) Across Service Ratings (0-5)", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "05_service_ratings_vs_satisfaction.png"), dpi=150, bbox_inches="tight")
plt.close()

saved_charts = sorted(os.listdir(EDA_DIR))
print(f"Saved {len(saved_charts)} EDA charts to '{EDA_DIR}': {saved_charts}")
print("Step 5 complete: Exploratory data analysis finished.")

# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
print("\n--- Step 6: Feature Engineering & Encoding ---")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

df_encoded = df_clean.copy()

# Encode target: Satisfied = 1, Neutral or Dissatisfied = 0
target_mapping = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
y = df_encoded["Satisfaction"].map(target_mapping)
X = df_encoded.drop(columns=["Satisfaction"])

# Binary categorical columns -> LabelEncoder (2 classes => compact 0/1 with no false ordering)
binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
label_encoders = {}
for col in binary_cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    mapping = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    print(f"  LabelEncoded '{col}': {mapping}")

# Multi-class categorical column ('Class') -> OneHotEncoder
# Justification: Prevents linear models (Logistic Regression) from assuming equal spacing
# between Economy, Economy Plus, and Business, while allowing trees to split each class directly.
ohe_class = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
class_encoded = ohe_class.fit_transform(X[["Class"]])
class_col_names = [f"Class_{cat}" for cat in ohe_class.categories_[0]]
class_df = pd.DataFrame(class_encoded, columns=class_col_names, index=X.index)

X = pd.concat([X.drop(columns=["Class"]), class_df], axis=1)
feature_columns = X.columns.tolist()

# Persist encoders and exact ordered feature column list for inference consistency
encoders_bundle = {
    "label_encoders": label_encoders,
    "onehot_class": ohe_class,
    "class_col_names": class_col_names,
    "target_mapping": target_mapping,
    "arrival_delay_median": float(arrival_median),
}
joblib.dump(encoders_bundle, os.path.join(MODELS_DIR, "encoders.joblib"))
joblib.dump(feature_columns, os.path.join(MODELS_DIR, "feature_columns.joblib"))

print(f"  OneHotEncoded 'Class' into columns: {class_col_names}")
print(f"Total encoded features: {len(feature_columns)}")
print("Saved encoders and feature_columns to models/.")
print("Step 6 complete: Feature engineering & encoding finished.")

# %%
# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
print("\n--- Step 7: Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"X_train shape: {X_train.shape}, y_train positive rate: {y_train.mean()*100:.2f}%")
print(f"X_test shape:  {X_test.shape},  y_test positive rate:  {y_test.mean()*100:.2f}%")
print("Step 7 complete: Stratified 80/20 split finished.")

# %%
# ==============================================================================
# Step 8: Feature Scaling (Fit ONLY on Training Set)
# ==============================================================================
print("\n--- Step 8: Feature Scaling ---")
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train), columns=feature_columns, index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test), columns=feature_columns, index=X_test.index
)

joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
print("Fitted StandardScaler on X_train ONLY and transformed X_train & X_test.")
print(f"Sample scaled feature means (X_train, should be ~0): {X_train_scaled.mean().abs().max():.2e} max |mean|")
print("Saved scaler to models/scaler.joblib.")
print("Step 8 complete: Feature scaling finished.")

# %%
# ==============================================================================
# Step 9: Model Building
# ==============================================================================
print("\n--- Step 9: Model Building ---")
# Regularized hyperparameters prevent tree models from memorizing noise (overfitting)
# while preserving enough capacity to avoid underfitting.
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12, min_samples_leaf=20, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

for name, clf in models.items():
    clf.fit(X_train_scaled, y_train)
    print(f"  Trained {name}.")
print("Step 9 complete: All four classifiers trained on scaled training data.")

# %%
# ==============================================================================
# Step 10: Model Evaluation & Comparison
# ==============================================================================
print("\n--- Step 10: Model Evaluation & Comparison ---")
results = []
roc_data = {}

for name, clf in models.items():
    y_train_pred = clf.predict(X_train_scaled)
    y_test_pred = clf.predict(X_test_scaled)
    y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_prob)
    cm = confusion_matrix(y_test, y_test_pred)

    results.append({
        "Model": name,
        "Train Accuracy": train_acc,
        "Test Accuracy": test_acc,
        "Overfit Gap": train_acc - test_acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
    })

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    roc_data[name] = (fpr, tpr, roc_auc)

    print(f"\n=== {name} ===")
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_test_pred, target_names=["Neutral or Dissatisfied", "Satisfied"], digits=4))

comparison_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
print("\nModel Comparison Table:")
print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

best_row = comparison_df.iloc[0]
best_model_name = best_row["Model"]
best_model = models[best_model_name]
print(f"\nWINNER: {best_model_name} with highest Test Accuracy = {best_row['Test Accuracy']:.4f} "
      f"(F1 = {best_row['F1 Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f}, Overfit Gap = {best_row['Overfit Gap']:+.4f})")

# Grouped bar chart of Accuracy / F1 / ROC-AUC across the 4 models
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.4f}",
                    (p.get_x() + p.get_width() / 2.0, h),
                    ha="center", va="bottom", fontsize=8, rotation=0)
ax.set_title("Model Comparison: Test Accuracy, F1 Score, and ROC-AUC", fontsize=13, fontweight="bold")
ax.set_ylim(0.75, 1.03)
ax.set_ylabel("Score")
ax.legend(title="Metric", loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "06_model_comparison.png"), dpi=150)
plt.close()

# Plot ROC curves for all 4 models
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_title("ROC Curves Comparison", fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "07_roc_curves.png"), dpi=150)
plt.close()
print("Step 10 complete: Model evaluation & comparison charts saved.")

# %%
# ==============================================================================
# Step 11: Feature Importance & Model Persistence
# ==============================================================================
print("\n--- Step 11: Feature Importance & Model Persistence ---")

def get_feature_importance(model_obj, feat_names):
    if hasattr(model_obj, "feature_importances_"):
        vals = model_obj.feature_importances_
    elif hasattr(model_obj, "coef_"):
        vals = np.abs(model_obj.coef_[0])
    else:
        raise ValueError("Model does not expose feature importances or coefficients.")
    return pd.DataFrame({"Feature": feat_names, "Importance": vals}).sort_values(
        by="Importance", ascending=False
    ).reset_index(drop=True)

winner_imp = get_feature_importance(best_model, feature_columns)
rf_imp = get_feature_importance(models["Random Forest"], feature_columns)

print(f"\nTop 10 Features — Winning Model ({best_model_name}):")
print(winner_imp.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nTop 10 Features — Random Forest (Comparison):")
print(rf_imp.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Side-by-side plot of top 12 features for the winning model and Random Forest
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
top_winner = winner_imp.head(12)
sns.barplot(data=top_winner, x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False, ax=axes[0])
axes[0].set_title(f"Top 12 Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")

top_rf = rf_imp.head(12)
sns.barplot(data=top_rf, x="Importance", y="Feature", hue="Feature", palette="magma", legend=False, ax=axes[1])
axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "08_feature_importance.png"), dpi=150)
plt.close()

# Persist best model and metadata for backend inference
best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
metadata_path = os.path.join(MODELS_DIR, "model_metadata.joblib")
joblib.dump(best_model, best_model_path)
joblib.dump({
    "best_model_name": best_model_name,
    "comparison": comparison_df.to_dict(orient="records"),
    "top_features": winner_imp.head(10).to_dict(orient="records"),
}, metadata_path)

print(f"\nPersisted best model ({best_model_name}) -> {best_model_path}")
print(f"Persisted model metadata -> {metadata_path}")
print("All artifacts in models/:", sorted(os.listdir(MODELS_DIR)))
print("Step 11 complete: Feature importance extracted and best model persisted.")





