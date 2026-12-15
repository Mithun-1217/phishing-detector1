"""
Phase 8 (Steps 8.1 - 8.5): Train, evaluate, cross-validate, and save ML models.
Compares LogisticRegression, RandomForest, ExtraTrees, SVM, and XGBoost,
logs TPR/TNR/Accuracy, and saves the best model to `results/final_model.pkl`.
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def compute_tpr_tnr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    tpr = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
    tnr = (tn / (tn + fp) * 100.0) if (tn + fp) else 0.0
    acc = accuracy_score(y_true, y_pred) * 100.0
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "tpr": round(float(tpr), 2),
        "tnr": round(float(tnr), 2),
        "accuracy": round(float(acc), 2),
    }


def build_models():
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1500, random_state=42)
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, random_state=42, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "SVM": make_pipeline(StandardScaler(), SVC(C=2.0, probability=True, random_state=42)),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        ),
    }


def main():
    df = pd.read_csv("data/training_data.csv")
    df = df.dropna().reset_index(drop=True)

    site_ids = df["site_id"] if "site_id" in df.columns else pd.Series(df.index.astype(str))
    X = df.drop(columns=["label", "site_id"], errors="ignore")
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test, sid_train, sid_test = train_test_split(
        X, y, site_ids, test_size=0.2, random_state=42, stratify=y
    )

    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = compute_tpr_tnr(y_test, preds)
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        metrics["cv_accuracy_mean"] = round(float(cv_scores.mean() * 100.0), 2)
        metrics["cv_accuracy_std"] = round(float(cv_scores.std() * 100.0), 2)
        results[name] = metrics

        print(f"\n--- {name} ---")
        print(
            f"Accuracy: {metrics['accuracy']:.2f}%  |  TPR: {metrics['tpr']:.2f}%  |  TNR: {metrics['tnr']:.2f}%"
        )
        print(
            f"5-fold CV Accuracy: {metrics['cv_accuracy_mean']:.2f}% (+/- {metrics['cv_accuracy_std']:.2f}%)"
        )
        print(classification_report(y_test, preds, target_names=["Legitimate", "Phishing"]))

    best_name = max(
        results.keys(),
        key=lambda k: (results[k]["accuracy"], results[k]["cv_accuracy_mean"]),
    )
    print(f"\nBest model selected: {best_name}")

    best_model = build_models()[best_name]
    best_model.fit(X_train, y_train)
    test_preds = best_model.predict(X_test)
    best_test_metrics = compute_tpr_tnr(y_test, test_preds)

    test_eval_df = X_test.copy()
    test_eval_df.insert(0, "site_id", sid_test.values)
    test_eval_df["actual_label"] = y_test.values
    test_eval_df["predicted_label"] = test_preds

    # Refit on full dataset for deployment
    best_model.fit(X, y)

    os.makedirs("results", exist_ok=True)
    joblib.dump(best_model, "results/final_model.pkl")
    test_eval_df.to_csv("results/test_predictions.csv", index=False)

    summary = {
        "dataset_rows": int(len(df)),
        "phishing_rows": int((y == 1).sum()),
        "legitimate_rows": int((y == 0).sum()),
        "feature_columns": list(X.columns),
        "best_model_name": best_name,
        "best_model_test_metrics": best_test_metrics,
        "all_models": results,
    }
    with open("results/training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved results/final_model.pkl and results/training_metrics.json")
    print(
        f"Final {best_name} Test -> TPR: {best_test_metrics['tpr']:.2f}%  "
        f"TNR: {best_test_metrics['tnr']:.2f}%  Accuracy: {best_test_metrics['accuracy']:.2f}%"
    )


if __name__ == "__main__":
    main()
