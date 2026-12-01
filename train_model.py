"""Train a weather-only drought model and export the files the Streamlit app needs.

Edit DATA_PATH / SHEET_NAME, then run:  python train_model.py
Creates in outputs/: drought_weather_model.joblib, model_metadata.json, dashboard_stats.json
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

DATA_PATH = "data.xlsx"            # your dataset (.xlsx or .csv)
SHEET_NAME = "Enhanced_Dataset"    # falls back to the first sheet if not found
OUT = "outputs"
TARGET = "Drought_Risk_Category"
LABELS = ["No Drought", "Moderate Drought", "Severe Drought"]
BASE = ["Rainfall_mm", "Max_Temp_C", "Min_Temp_C", "Humidity_pct",
        "Evapotranspiration_mm", "Soil_Moisture_pct"]
FEATURES = BASE + ["Mean_Temp_C", "Temperature_Range_C"]
SEED = 42
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- load + clean
if DATA_PATH.lower().endswith(".csv"):
    df = pd.read_csv(DATA_PATH)
else:
    xls = pd.ExcelFile(DATA_PATH)
    df = xls.parse(SHEET_NAME if SHEET_NAME in xls.sheet_names else xls.sheet_names[0])

df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(str).str.strip()
df = df.drop_duplicates().reset_index(drop=True)
unknown = set(df[TARGET].unique()) - set(LABELS)
if unknown:
    raise ValueError(f"Unexpected drought categories: {unknown}")

for c in BASE:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df.loc[df["Rainfall_mm"] < 0, "Rainfall_mm"] = np.nan
for c in ["Humidity_pct", "Soil_Moisture_pct"]:
    df.loc[~df[c].between(0, 100), c] = np.nan
df.loc[df["Max_Temp_C"] < df["Min_Temp_C"], ["Max_Temp_C", "Min_Temp_C"]] = np.nan
df["Mean_Temp_C"] = (df["Max_Temp_C"] + df["Min_Temp_C"]) / 2
df["Temperature_Range_C"] = df["Max_Temp_C"] - df["Min_Temp_C"]

X = df[FEATURES]
y = df[TARGET].map({l: i for i, l in enumerate(LABELS)})
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def pipe(clf):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", clf)])


# ---------------------------------------------------------------- models
searches = {
    "Decision Tree": GridSearchCV(
        pipe(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
        {"model__max_depth": [3, 5, 7, 10, None],
         "model__min_samples_split": [2, 5, 10, 20],
         "model__min_samples_leaf": [1, 2, 4, 8]},
        scoring="f1_macro", cv=cv, n_jobs=-1),
    "Random Forest": RandomizedSearchCV(
        pipe(RandomForestClassifier(class_weight="balanced_subsample",
                                    random_state=SEED, n_jobs=-1)),
        {"model__n_estimators": [150, 250, 400],
         "model__max_depth": [None, 5, 10, 15],
         "model__min_samples_split": [2, 5, 10],
         "model__min_samples_leaf": [1, 2, 4],
         "model__max_features": ["sqrt", "log2"]},
        n_iter=15, scoring="f1_macro", cv=cv, n_jobs=-1, random_state=SEED),
}
try:
    import xgboost
    from xgboost import XGBClassifier
    searches["XGBoost"] = RandomizedSearchCV(
        pipe(XGBClassifier(objective="multi:softprob", num_class=3,
                           eval_metric="mlogloss", random_state=SEED, n_jobs=-1)),
        {"model__n_estimators": [150, 250, 400], "model__max_depth": [2, 3, 4, 5],
         "model__learning_rate": [0.02, 0.05, 0.1], "model__subsample": [0.8, 1.0]},
        n_iter=15, scoring="f1_macro", cv=cv, n_jobs=-1, random_state=SEED)
except ImportError:
    xgboost = None
    print("xgboost not installed - skipping XGBoost.")

results, fitted = [], {}
for name, search in searches.items():
    if name == "XGBoost":
        search.fit(X_tr, y_tr, model__sample_weight=compute_sample_weight("balanced", y_tr))
    else:
        search.fit(X_tr, y_tr)
    pred = search.predict(X_te)
    results.append({
        "Model": name,
        "CV_Macro_F1": search.best_score_,
        "Test_Accuracy": accuracy_score(y_te, pred),
        "Test_Balanced_Accuracy": balanced_accuracy_score(y_te, pred),
        "Test_Macro_F1": f1_score(y_te, pred, average="macro", zero_division=0),
    })
    fitted[name] = search.best_estimator_
    print(name, "CV macro F1:", round(search.best_score_, 4))

best_row = max(results, key=lambda r: r["CV_Macro_F1"])   # chosen on CV, not on test
best_name, best_model = best_row["Model"], fitted[best_row["Model"]]
best_pred = best_model.predict(X_te)

imp = permutation_importance(best_model, X_te, y_te, scoring="f1_macro",
                             n_repeats=10, random_state=SEED, n_jobs=-1)
importance = (pd.DataFrame({"Feature": FEATURES, "Importance_Mean": imp.importances_mean})
              .sort_values("Importance_Mean", ascending=False))


# ---------------------------------------------------------------- export
def native(o):
    if isinstance(o, dict):
        return {str(k): native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [native(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 4)
    return o


counts = df[TARGET].value_counts().reindex(LABELS, fill_value=0)
stats = {
    "labels": LABELS,
    "total_records": len(df),
    "class_counts": counts.to_dict(),
    "class_pct": (counts / len(df) * 100).round(2).to_dict(),
    "weather_means_by_category": df.groupby(TARGET)[BASE].mean().reindex(LABELS).to_dict(),
    "region_by_category": (
        pd.crosstab(df["Region"], df[TARGET]).reindex(columns=LABELS, fill_value=0).to_dict("index")
        if "Region" in df.columns else None),
    "model_metrics": results,
    "best_model": best_name,
    "feature_importance": importance.to_dict("records"),
    "confusion_matrix": confusion_matrix(y_te, best_pred, labels=[0, 1, 2]).tolist(),
}
meta = {
    "best_model_name": best_name,
    "risk_labels": LABELS,
    "features": FEATURES,
    "base_inputs": BASE,
    "software_versions": {"scikit_learn": sklearn.__version__,
                          "xgboost": xgboost.__version__ if xgboost else None},
}

joblib.dump(best_model, f"{OUT}/drought_weather_model.joblib")
for fname, obj in [("dashboard_stats.json", stats), ("model_metadata.json", meta)]:
    with open(f"{OUT}/{fname}", "w", encoding="utf-8") as f:
        json.dump(native(obj), f, indent=2)

print("\nBest model:", best_name)
print("Saved files:", sorted(os.listdir(OUT)))
print(f"scikit-learn=={sklearn.__version__}", f"xgboost=={xgboost.__version__}" if xgboost else "")
