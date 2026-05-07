from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier

from src.ml.features import add_features, get_feature_columns


def load_data() -> pd.DataFrame:
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "processed" / "crm_decision_dataset.csv"

    return pd.read_csv(data_path)


def build_preprocessor(numerical_features, categorical_features, binary_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features),
        ("bin", "passthrough", binary_features),
    ])


def build_logreg(preprocessor):
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def build_xgb(preprocessor):
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        scale_pos_weight=8,
        random_state=42,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def evaluate(name, pipeline, X_test, y_test):
    print(f"\n=== {name} ===")

    y_proba = pipeline.predict_proba(X_test)[:, 1]

    roc = roc_auc_score(y_test, y_proba)
    print(f"ROC AUC: {roc:.4f}")

    for threshold in [0.3, 0.5, 0.7]:
        print(f"\nThreshold: {threshold}")
        y_pred = (y_proba >= threshold).astype(int)
        print(classification_report(y_test, y_pred))

    return roc


def save_models(logreg_pipeline, xgb_pipeline):
    project_root = Path(__file__).resolve().parents[2]
    artifacts_path = project_root / "artifacts"

    artifacts_path.mkdir(exist_ok=True)

    joblib.dump(logreg_pipeline, artifacts_path / "logreg_model.joblib")
    joblib.dump(xgb_pipeline, artifacts_path / "xgb_model.joblib")

    print("\nModels saved:")
    print(" - logreg_model.joblib")
    print(" - xgb_model.joblib")


def main():
    df = load_data()
    df = add_features(df)

    X = df.drop(columns=["escalated", "message"])
    y = df["escalated"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    numerical_features, categorical_features, binary_features = get_feature_columns()

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
        binary_features,
    )

    logreg_pipeline = build_logreg(preprocessor)
    xgb_pipeline = build_xgb(preprocessor)

    print("\nTraining Logistic Regression...")
    logreg_pipeline.fit(X_train, y_train)
    logreg_roc = evaluate("Logistic Regression", logreg_pipeline, X_test, y_test)

    print("\nTraining XGBoost...")
    xgb_pipeline.fit(X_train, y_train)
    xgb_roc = evaluate("XGBoost", xgb_pipeline, X_test, y_test)

    print("\nModel comparison:")
    print(f"LogReg ROC AUC: {logreg_roc:.4f}")
    print(f"XGBoost ROC AUC: {xgb_roc:.4f}")

    save_models(logreg_pipeline, xgb_pipeline)


if __name__ == "__main__":
    main()