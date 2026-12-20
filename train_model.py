import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC

EXCEL_PATH = "Kelompok9.xlsx"
TARGET_COL = "default payment next month"

df = pd.read_excel(EXCEL_PATH, sheet_name="Data", header=1)
pay_col = "PAY_0" if "PAY_0" in df.columns else "PAY_1"

df_no_id = df.drop(columns=["ID"]) if "ID" in df.columns else df.copy()
train_df, test_df = train_test_split(
    df_no_id, test_size=0.2, random_state=42, stratify=df_no_id[TARGET_COL]
)

def clean_demographics(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    out["EDUCATION"] = out["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    out["MARRIAGE"] = out["MARRIAGE"].replace({0: 3})
    return out

train_clean = clean_demographics(train_df)
test_clean = clean_demographics(test_df)

X_train = train_clean.drop(columns=[TARGET_COL])
y_train = train_clean[TARGET_COL]
X_test = test_clean.drop(columns=[TARGET_COL])
y_test = test_clean[TARGET_COL]

pay_cols = [c for c in X_train.columns if c.startswith("PAY_") and not c.startswith("PAY_AMT")]
cat_cols = [c for c in ["SEX", "EDUCATION", "MARRIAGE"] + pay_cols if c in X_train.columns]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
    ],
    remainder="passthrough",
)

model_pipeline = ImbPipeline([
    ("prep", preprocessor),
    ("smotenc", SMOTENC(categorical_features=list(range(len(cat_cols))), random_state=42)),
    ("rf", RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1
    )),
])

scoring = {
    "accuracy": "accuracy",
    "precision_default": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall_default": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1_default": make_scorer(f1_score, pos_label=1, zero_division=0),
    "f1_macro": "f1_macro",
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_res = cross_validate(model_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

model_pipeline.fit(X_train, y_train)
test_pred = model_pipeline.predict(X_test)

bundle = {
    "pipeline": model_pipeline,
    "feature_columns": list(X_train.columns),
    "pay_col": pay_col,
    "currency": "NT$",
    "metrics_test": {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision_default": float(precision_score(y_test, test_pred, pos_label=1, zero_division=0)),
        "recall_default": float(recall_score(y_test, test_pred, pos_label=1, zero_division=0)),
        "f1_default": float(f1_score(y_test, test_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
    },
    "cv_mean": {k: float(cv_res[f"test_{k}"].mean()) for k in scoring},
    "cv_std": {k: float(cv_res[f"test_{k}"].std()) for k in scoring},
}

joblib.dump(bundle, "model_credit_default.joblib", compress=3)
print("Selesai: model_credit_default.joblib tersimpan.")