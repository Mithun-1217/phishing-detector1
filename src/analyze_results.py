"""
Phase 9 (Steps 9.1 - 9.4): Analyze results deeply.
Generates:
  - results/confusion_matrix.png
  - results/feature_importance.png
  - results/model_comparison.png
  - results/misclassification_analysis.md & .json
  - results/paper_comparison.csv
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_test, preds, out_path="results/confusion_matrix.png"):
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legit", "Phishing"],
        yticklabels=["Legit", "Phishing"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Held-Out Test Set)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_feature_importance(model, feature_names, out_path="results/feature_importance.png"):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "named_steps"):
        last_step = list(model.named_steps.values())[-1]
        if hasattr(last_step, "coef_"):
            importances = abs(last_step.coef_[0])
        else:
            return []
    else:
        return []

    pairs = sorted(zip(feature_names, importances), key=lambda x: -x[1])
    print("\n=== Feature Importances ===")
    for name, score in pairs:
        print(f"  {name}: {score:.4f}")

    top_pairs = pairs[:15][::-1]
    names = [p[0] for p in top_pairs]
    vals = [p[1] for p in top_pairs]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names, vals, color="#2b6cb0")
    ax.set_xlabel("Importance Score")
    ax.set_title("Top Feature Importances")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")
    return [(n, round(float(v), 5)) for n, v in pairs]


def plot_model_comparison(metrics_json, out_path="results/model_comparison.png"):
    all_models = metrics_json["all_models"]
    labels = list(all_models.keys()) + ["Tan et al. (2023) Base Paper"]
    tprs = [all_models[m]["tpr"] for m in all_models] + [99.40]
    tnrs = [all_models[m]["tnr"] for m in all_models] + [97.80]
    accs = [all_models[m]["accuracy"] for m in all_models] + [98.60]

    x = range(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar([i - width for i in x], tprs, width=width, label="TPR (%)", color="#2f855a")
    ax.bar(x, tnrs, width=width, label="TNR (%)", color="#2b6cb0")
    ax.bar([i + width for i in x], accs, width=width, label="Accuracy (%)", color="#d69e2e")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Model Performance vs. Base Paper (Tan et al., 2023)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def categorize_failure(row, meta):
    reasons = []
    if row["has_logo_candidate"] == 0:
        reasons.append("No logo candidate detected (empty/SVG/CSS background)")
    else:
        if row["F4_std_dev"] < 15 or row["F7_colourfulness"] < 10:
            reasons.append("Low-contrast / black-and-white logo")
        if row["F6_dim_ratio"] < 0.15:
            reasons.append("Near-square logo geometry")
        if row["not_logo_score"] > 2.5:
            reasons.append("Ambiguous / possibly wrong logo selected")

    if row["actual_label"] == 1 and row["keyword_url_match"] > 0:
        reasons.append("Keyword-domain overlap (generic/brand keyword present in URL)")
    elif row["actual_label"] == 0 and row["keyword_url_match"] == 0 and row["ocr_domain_match"] == 0:
        reasons.append("Keyword & OCR mismatch (non-English, short brand, or image-only page)")

    if not reasons:
        reasons.append("Borderline visual + textual feature combination")
    return "; ".join(reasons)


def analyze_misclassifications(test_df, meta_map):
    mis = test_df[test_df["actual_label"] != test_df["predicted_label"]].copy()
    records = []
    category_counts = {}

    for _, row in mis.iterrows():
        sid = row["site_id"]
        meta = meta_map.get(sid, {})
        reason = categorize_failure(row, meta)
        for part in reason.split("; "):
            category_counts[part] = category_counts.get(part, 0) + 1

        records.append({
            "site_id": sid,
            "actual": "Phishing" if row["actual_label"] == 1 else "Legitimate",
            "predicted": "Phishing" if row["predicted_label"] == 1 else "Legitimate",
            "url": meta.get("url", ""),
            "domain": meta.get("domain", ""),
            "tier": meta.get("tier", ""),
            "has_logo": int(row["has_logo_candidate"]),
            "keywords": meta.get("keywords", []),
            "ocr_text": meta.get("ocr_text", ""),
            "keyword_url_match": round(float(row["keyword_url_match"]), 3),
            "screenshot_path": meta.get("screenshot_path", ""),
            "failure_category": reason,
        })

    with open("results/misclassification_analysis.json", "w", encoding="utf-8") as f:
        json.dump({"total_misclassified": len(records), "categories": category_counts, "samples": records}, f, indent=2)

    lines = [
        "# Misclassification Analysis",
        "",
        f"Total test samples: {len(test_df)} | Misclassified: {len(records)}",
        "",
        "## Failure Categories",
        "",
        "| Failure Category | Count |",
        "| --- | ---: |",
    ]
    for cat, cnt in sorted(category_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {cat} | {cnt} |")

    lines += [
        "",
        "## Sample-by-Sample Inspection",
        "",
        "| Site ID | Actual | Predicted | Domain | Has Logo | Keywords | OCR Text | Failure Category |",
        "| --- | --- | --- | --- | :---: | --- | --- | --- |",
    ]
    for rec in records[:40]:
        kws = ", ".join(rec["keywords"][:3])
        ocr = (rec["ocr_text"] or "")[:25].replace("|", "/")
        lines.append(
            f"| {rec['site_id']} | {rec['actual']} | {rec['predicted']} | {rec['domain']} | "
            f"{rec['has_logo']} | {kws} | {ocr} | {rec['failure_category']} |"
        )

    with open("results/misclassification_analysis.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved misclassification analysis ({len(records)} samples) to results/misclassification_analysis.md")


def main():
    model = joblib.load("results/final_model.pkl")
    test_df = pd.read_csv("results/test_predictions.csv")
    with open("results/training_metrics.json", encoding="utf-8") as f:
        metrics_json = json.load(f)
    meta_map = {}
    if os.path.exists("results/site_metadata.json"):
        with open("results/site_metadata.json", encoding="utf-8") as f:
            meta_map = json.load(f)

    plot_confusion_matrix(test_df["actual_label"], test_df["predicted_label"])
    importances = plot_feature_importance(model, metrics_json["feature_columns"])
    metrics_json["feature_importances"] = importances
    with open("results/training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)

    plot_model_comparison(metrics_json)
    analyze_misclassifications(test_df, meta_map)

    # Step 9.4 Comparison table
    best_name = metrics_json["best_model_name"]
    best_m = metrics_json["best_model_test_metrics"]
    comp_df = pd.DataFrame([
        {"Technique": "Base paper (Tan et al. 2023)", "TPR (%)": 99.40, "TNR (%)": 97.80, "Accuracy (%)": 98.60},
        {"Technique": f"Our model ({best_name})", "TPR (%)": best_m["tpr"], "TNR (%)": best_m["tnr"], "Accuracy (%)": best_m["accuracy"]},
    ])
    comp_df.to_csv("results/paper_comparison.csv", index=False)
    print("\n=== Base Paper Comparison ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
