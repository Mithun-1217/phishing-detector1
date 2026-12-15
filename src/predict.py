"""
Live URL Phishing Prediction CLI & Reusable Inference Module.

Usage:
    python src/predict.py https://example.com
"""

import argparse
import hashlib
import json
import os
import sys
import time

import joblib
import pandas as pd

from browser_utils import get_driver
from feature_pipeline import FEATURE_COLUMNS, extract_page_features


def _load_model_and_columns(model_path="results/final_model.pkl", metrics_path="results/training_metrics.json"):
    model = joblib.load(model_path)
    cols = FEATURE_COLUMNS
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            data = json.load(f)
            if data.get("feature_columns"):
                cols = data["feature_columns"]
    return model, cols


def _build_signals(feats, meta):
    signals = []
    stem = meta.get("registrable_stem") or ""
    if feats["exact_stem_match"] > 0:
        signals.append(f"Brand keyword exactly matches registrable domain stem ('{stem}').")
    elif feats["keyword_url_match"] > 0:
        signals.append("Page keyword appears as partial/subdomain string in URL without exact stem match.")
    else:
        signals.append("Top page keywords do not match the website domain.")

    if feats["brand_in_subdomain_mismatch"]:
        signals.append("Brand keyword detected in subdomain rather than registrable apex domain.")
    if feats["brand_hyphen_spoof"]:
        signals.append("Hyphenated domain contains brand keyword as a partial token.")
    if feats["has_password_input"]:
        signals.append("Page contains a password input field.")
    if feats["external_form_actions"] > 0:
        signals.append(f"Form submits to {int(feats['external_form_actions'])} external domain(s).")
    if feats["has_logo_candidate"]:
        signals.append(
            f"Logo candidate extracted ({int(feats['num_candidates'])} valid; "
            f"OCR={repr(meta.get('ocr_text', ''))})."
        )
    else:
        signals.append("No pre-filtered logo candidate found in initial viewport.")
    return signals


def predict_url(
    url,
    model_path="results/final_model.pkl",
    metrics_path="results/training_metrics.json",
    artifacts_dir="results/live_demo",
):
    """Render a live URL in headless Chrome, extract joint features, and classify."""
    target_url = url.strip()
    if not target_url.startswith(("http://", "https://")):
        target_url = "https://" + target_url

    model, feature_cols = _load_model_and_columns(model_path, metrics_path)
    slug = hashlib.md5(f"{target_url}_{time.time()}".encode("utf-8")).hexdigest()[:10]
    os.makedirs(artifacts_dir, exist_ok=True)
    screenshot_path = os.path.join(artifacts_dir, f"screen_{slug}.png")
    logo_path = os.path.join(artifacts_dir, f"logo_{slug}.png")

    driver = get_driver(page_load_timeout=25)
    try:
        feats, meta = extract_page_features(
            driver=driver,
            render_target=target_url,
            page_url=target_url,
            html_content=None,
            screenshot_path=screenshot_path,
            overwrite_screenshot=True,
            logo_out_path=logo_path,
            wait_seconds=1.2,
        )
    finally:
        driver.quit()

    row_df = pd.DataFrame([{c: feats.get(c, 0.0) for c in feature_cols}])
    pred_label = int(model.predict(row_df)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row_df)[0]
        legit_prob = float(probs[0])
        phish_prob = float(probs[1])
    else:
        phish_prob = float(pred_label)
        legit_prob = 1.0 - phish_prob

    verdict = "Phishing" if pred_label == 1 else "Legitimate"
    confidence = phish_prob if pred_label == 1 else legit_prob

    return {
        "url": target_url,
        "domain": meta["domain"],
        "registrable_stem": meta["registrable_stem"],
        "prediction": verdict,
        "label": pred_label,
        "phishing_probability": round(phish_prob * 100.0, 2),
        "legitimate_probability": round(legit_prob * 100.0, 2),
        "confidence": round(confidence * 100.0, 2),
        "keywords": meta["keywords"],
        "ocr_text": meta["ocr_text"],
        "has_logo_candidate": bool(meta["has_logo_candidate"]),
        "num_valid_candidates": meta["num_valid_candidates"],
        "screenshot_path": meta["screenshot_path"] if os.path.exists(screenshot_path) else None,
        "logo_path": meta["logo_path"] if meta.get("logo_path") and os.path.exists(logo_path) else None,
        "key_signals": _build_signals(feats, meta),
        "features": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in feats.items()},
    }


def main():
    parser = argparse.ArgumentParser(description="Live URL Phishing Website Detector")
    parser.add_argument("url", help="Target website URL to classify")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    result = predict_url(args.url)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("\n=== Phishing Detection Result ===")
    print(f"URL:        {result['url']}")
    print(f"Domain:     {result['domain']} (stem: {result['registrable_stem']})")
    print(f"Prediction: {result['prediction'].upper()} ({result['confidence']:.2f}% confidence)")
    print(f"  Phishing Prob:   {result['phishing_probability']:.2f}%")
    print(f"  Legitimate Prob: {result['legitimate_probability']:.2f}%")
    print(f"Keywords:   {', '.join(result['keywords']) or '(none)'}")
    print(f"Logo OCR:   {repr(result['ocr_text'])}")
    print("Key Signals:")
    for sig in result["key_signals"]:
        print(f"  - {sig}")
    if result["screenshot_path"]:
        print(f"Screenshot: {result['screenshot_path']}")
    if result["logo_path"]:
        print(f"Top Logo:   {result['logo_path']}")


if __name__ == "__main__":
    main()
