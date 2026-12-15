# Hybrid ML-Based Phishing Website Detection

Implementation of a hybrid phishing detection system inspired by *Hybrid Phishing Detection Using Joint Visual and Textual Identity* (Tan et al., 2023), replacing live search-engine queries with supervised machine learning over joint visual logo descriptors, Tesseract OCR, registrable-domain (`eTLD+1`) identity checks, and DOM form/link features—complete with a live URL prediction CLI and web demo.

## Project Structure

```text
phishing-detector/
├── data/
│   ├── phishing_urls.txt          # Collected candidate phishing URLs
│   ├── legitimate_urls.txt        # Collected Tranco Top-1M URLs (DS-1 & DS-2 tiers)
│   ├── legitimate_meta.json       # Tranco rank and tier metadata
│   ├── training_data.csv          # Master feature table (1,092 rows x 30 columns)
│   ├── phishing/                  # Downloaded & cleaned phishing pages (632 sites)
│   └── legitimate/                # Downloaded & cleaned legitimate pages (460 sites)
├── screenshots/                   # Full-page Chrome screenshots for error inspection
├── src/
│   ├── collect_urls.py            # Fetch phishing feeds & Tranco Top-1M lists
│   ├── download_pages.py          # Download webpages with wget & deduplicate
│   ├── topup_dataset.py           # Concurrent top-up & HTML fallback downloader
│   ├── topup_phishing.py          # Top up phishing samples from PhishUnt
│   ├── browser_utils.py           # Headless Chrome setup via Selenium
│   ├── logo_candidates.py         # Cascaded <img> / <svg> / CSS background extraction
│   ├── visual_features.py         # Section 3.1.2 pre-filtering & visual features F1-F8
│   ├── textual_features.py        # Weighted keywords, eTLD+1 stem matching, OCR & DOM
│   ├── feature_pipeline.py        # Shared training & inference feature extractor
│   ├── test_one_site.py           # Single-site pipeline verification script
│   ├── build_dataset.py           # End-to-end feature assembly into data/training_data.csv
│   ├── train_model.py             # Train/evaluate LR, RF, ExtraTrees, SVM, XGBoost
│   ├── analyze_results.py         # Plots, feature importance, paper comparison & error audit
│   ├── generate_diagram.py        # Generate report/architecture_diagram.png
│   ├── predict.py                 # Live URL prediction CLI & module
│   └── demo_app.py                # Live web dashboard (http://127.0.0.1:8501)
├── results/
│   ├── final_model.pkl            # Trained XGBClassifier
│   ├── training_metrics.json      # Full model metrics, CV scores & feature importances
│   ├── test_predictions.csv       # Held-out test predictions (N=219)
│   ├── paper_comparison.csv       # Comparison vs. Tan et al. (2023)
│   ├── confusion_matrix.png       # Confusion matrix plot
│   ├── feature_importance.png     # Top feature importance chart
│   ├── model_comparison.png       # Model vs. base paper bar chart
│   └── misclassification_analysis.md
└── report/
    ├── architecture_diagram.png   # System architecture diagram
    └── final_report.md            # Complete research-style project report
```

## Setup & Usage

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the offline training & analysis pipeline:

```bash
python src/collect_urls.py
python src/download_pages.py
python src/test_one_site.py
python src/build_dataset.py
python src/train_model.py
python src/analyze_results.py
python src/generate_diagram.py
```

## Live URL Prediction Demo

**Command-Line Prediction:**

```bash
./venv/bin/python src/predict.py https://github.com
```

**Interactive Web Dashboard:**

```bash
./venv/bin/python src/demo_app.py --port 8501
```

Then open `http://127.0.0.1:8501` in your browser to scan any URL and inspect its rendered screenshot, extracted logo crop, keywords, OCR output, decision signals, and full feature vector.

## Key Results (Held-Out Test Set, N = 219)

| Model | Test Accuracy | TPR | TNR | 5-Fold CV Accuracy |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 90.87% | 89.76% | 92.39% | 91.12% ± 1.80% |
| SVM (RBF) | 89.95% | 89.76% | 90.22% | 90.66% ± 1.91% |
| Extra Trees | 92.24% | 95.28% | 88.04% | 93.59% ± 1.30% |
| Random Forest | 93.15% | 96.06% | 89.13% | 93.86% ± 0.47% |
| **XGBoost (Final Selected)** | **94.52%** | **96.85%** | **91.30%** | **94.32% ± 0.94%** |
| Base Paper (Tan et al., 2023) | 98.60% | 99.40% | 97.80% | — |

See [report/final_report.md](report/final_report.md) for the complete methodology, charts, and misclassification analysis.
