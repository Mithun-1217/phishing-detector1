# Machine Learning Based Phishing Website Detection Using Joint Visual and Textual Identity

**Project Report**  
**Base Paper:** *Hybrid Phishing Detection Using Joint Visual and Textual Identity* (Tan et al., 2023)  
**Date:** December 15, 2026

---

## Abstract

Phishing websites deceive users by visually mimicking trusted brands while hosting credential-harvesting pages on attacker-controlled domains. Conventional blocklist and rule-based heuristics struggle against zero-day phishing domains that appear and vanish within hours. Inspired by Tan et al. (2023), this project implements and evaluates an end-to-end machine learning phishing detector that combines **visual logo features**, **optical character recognition (OCR)**, and **registrable-domain (`eTLD+1`) textual and DOM identity consistency** without relying on live search-engine queries at inference time. We collected and cleaned **1,092 live webpages** (**632** phishing URLs from OpenPhish, PhishUnt, and Phishing.Database; **460** legitimate URLs from Tranco Top-1M across ranks 1–2,500 and 5,000–7,500). Using headless Google Chrome via Selenium, we extracted viewport logo candidates (`<img>` with `<svg>` and CSS `background-image` fallbacks), computed 8 visual descriptors ($F_1$–$F_8$), applied Tesseract OCR, and measured weighted HTML keyword, `<title>`, registrable-stem alignment, and DOM link/form indicators. Five classifiers—Logistic Regression, Random Forest, Extra Trees, Support Vector Machine (SVM), and XGBoost—were benchmarked using an 80/20 stratified split and 5-fold cross-validation. **XGBoost** achieved the strongest performance with **94.52% test accuracy**, **96.85% True Positive Rate (TPR)**, **91.30% True Negative Rate (TNR)**, and **94.32% 5-fold cross-validation accuracy**. A structured misclassification analysis across the remaining 12 held-out errors shows how missing logo elements and search-backed apex verification explain the remaining margin relative to Tan et al.'s search-augmented baseline (98.60% accuracy).

---

## 1. Introduction

Phishing attacks remain one of the most prevalent initial access vectors on the web. Rather than exploiting software vulnerabilities, attackers construct counterfeit login or payment pages that imitate the visual layout, branding, and logos of legitimate organizations (banks, cloud providers, social networks, and e-commerce platforms) on lookalike or compromised domains. Because phishing campaigns frequently rotate URLs within hours, static blocklists suffer from an unavoidable detection window lag, while rigid hand-crafted rules are brittle against obfuscated HTML or novel domain patterns.

When human users evaluate an unfamiliar webpage, they intuitively verify **identity consistency**: they look at the prominent logo at the top of the page (visual identity) and check whether the surrounding text and brand references match the domain in the browser address bar (textual identity). Tan et al. (2023) formalized this intuition in *Hybrid Phishing Detection Using Joint Visual and Textual Identity* [1], combining automated logo detection with brand-keyword identity verification.

**Objective:** The goal of this project is to build a reproducible, end-to-end machine learning pipeline—plus a live URL prediction CLI and web demo—that automates data collection, headless browser rendering, visual logo feature extraction, OCR and registrable-domain keyword analysis, supervised model training, and error analysis, replacing live search-engine verification queries with offline-capable supervised ML classification.

---

## 2. Related Work

Phishing detection research has evolved across URL heuristics, content-based models, visual similarity matching, and hybrid identity verification:

1. **Feature-Rich Heuristic & ML Frameworks (CANTINA+):** Xiang et al. [2] proposed CANTINA+, combining URL structure, HTML DOM attributes, login form presence, and search-engine/WHOIS reputation signals into a supervised ML feature vector. While effective on classical phishing kits, reliance on third-party search queries introduces network latency and external API dependencies.
2. **Logo-Based Phishing Detection (Chiew et al.):** Chiew et al. [3] demonstrated that extracting a webpage's brand logo and verifying identity consistency against the registered domain exposes brand impersonation even when attackers obfuscate HTML text.
3. **Search-Engine Identity Verification (PhishWHO):** Tan et al. [4] introduced weighted URL-keyword extraction and identity verification via search engines to determine whether a page's claimed identity matches its host domain.
4. **Holistic Deep Visual Similarity (VisualPhishNet):** Abdelnabi et al. [5] trained triplet Convolutional Neural Networks (CNNs) over full-page screenshots to measure visual similarity against a reference corpus of trusted websites, enabling zero-day clone detection at higher GPU/inference cost.
5. **Two-Stage Brand Identification (Phishpedia):** Lin et al. [6] paired an object detector for locating webpage logos with a Siamese neural network for matching logos against a protected-brand reference database, achieving explainable brand attribution.
6. **Hybrid Joint Visual and Textual Identity (Base Paper — Tan et al., 2023):** Tan et al. [1] unified logo candidate pre-filtering, 8 visual logo features, and 3-tier textual/brand keyword matching in *Expert Systems with Applications*, reporting **99.40% TPR**, **97.80% TNR**, and **98.60% overall accuracy** while reducing false positives on legitimate websites.

Building directly on [1], our implementation preserves the visual candidate pre-filtering rules and 8 visual features alongside weighted keyword extraction and Tesseract OCR, while extending logo extraction with `<svg>` and CSS `background-image` fallbacks, registrable `eTLD+1` stem matching, and supervised ensemble classification (XGBoost / Random Forest) so inference runs without external search-engine queries.

---

## 3. Proposed Method

### 3.1 System Architecture

Figure 1 illustrates the end-to-end detection pipeline:

![Hybrid ML-Based Phishing Website Detection Architecture](architecture_diagram.png)

*Figure 1: System architecture transforming a downloaded or live webpage and URL into joint visual and textual identity features for supervised ML classification.*

### 3.2 Visual Feature Extraction

1. **Browser Rendering & Cascaded Candidate Extraction:** Each webpage is loaded in headless Google Chrome (`1366×768` viewport) via Selenium (`src/browser_utils.py`, `src/logo_candidates.py`). We first collect `<img>` elements within the initial viewport (`width > 10px`, `height > 10px`). Whenever zero `<img>` elements pass the Section 3.1.2 pre-filter, extraction cascades to inline `<svg>` elements and then to visible header/logo elements styled with CSS `background-image: url(...)`.
2. **Pre-Filtering Rules (Tan et al., Section 3.1.2):** Candidates are discarded if `width <= 10` or `height <= 10`, `width > viewport_w / 3`, `height > viewport_h / 3`, or if aspect ratio is extreme (`width / height > 15` or `height / width > 2`).
3. **Top Logo Selection & 8 Visual Features (`src/visual_features.py`):** Surviving candidates are ranked by `not_logo_like_score`, which favors upper-header placement, visual contrast, low horizontal blank padding, and logo-scale proportions while penalizing tiny (`<30×30`) UI icons. For the top-ranked candidate, we compute:
   - **$F_1$ (`F1_vertical_pos`):** Normalized vertical position $y / V_h$.
   - **$F_2$ (`F2_horizontal_pos`):** Normalized horizontal position $x / V_w$.
   - **$F_3$ (`F3_vertical_region`):** Binary half-page indicator ($0$ if $y < V_h / 2$, else $1$).
   - **$F_4$ (`F4_std_dev`):** Grayscale pixel intensity standard deviation (measures visual detail/contrast).
   - **$F_5$ (`F5_padding`):** Fraction of near-zero-variance image columns ($\sigma_{\text{col}} < 2$).
   - **$F_6$ (`F6_dim_ratio`):** Aspect-ratio deviation from square, $|1.0 - (h / w)|$.
   - **$F_7$ (`F7_colourfulness`):** Hasler–Süsstrunk colourfulness metric $\sqrt{\sigma_{rg}^2 + \sigma_{yb}^2}$ where $rg = |R - G|$ and $yb = |0.5(R + G) - B|$.
   - **$F_8$ (`F8_size_score`):** Normalized area ratio relative to a $15 \times 15$ baseline, $|(\text{area} / 225) - 1.0|$.

### 3.3 Textual, Registrable-Domain & DOM Identity Feature Extraction

Using BeautifulSoup (`src/textual_features.py`), visible text (excluding `<script>`, `<style>`, and `<noscript>`) is tokenized into alphabetic terms ($\ge 3$ characters), removing generic stopwords. Terms appearing in `<a href>` link targets receive weight $+1$ and terms in `<title>` receive $+1$, yielding the top-5 page keywords. We run **Tesseract OCR** (`ocr_logo_text`) on the top logo candidate (upscaled when $<160\text{px}$ wide) and split each hostname into `(subdomain, registrable_stem, tld_suffix)` (handling common two-level public suffixes such as `.co.uk`, `.com.br`, `.com.mx`, `.ac.uk`). From this we compute:
- `keyword_url_match` & `exact_stem_match`: substring vs. exact registrable-stem alignment of top-5 keywords.
- `brand_in_subdomain_mismatch` & `brand_hyphen_spoof`: flags when a brand keyword appears inside a subdomain or hyphenated lookalike stem (`mirror-google.com`, `play-amazon.site`) without matching the true apex stem.
- `title_domain_match` & `title_exact_stem_match`: `<title>` keyword alignment with the domain and apex stem.
- `ocr_domain_match`, `ocr_has_text`, and `alt_domain_match`: logo OCR and alt-text alignment with the domain.
- DOM & structural signals: `has_password_input`, `external_form_actions`, `external_link_ratio`, `null_link_ratio`, `domain_length`, `num_subdomains`, `has_hyphen_in_domain`, and `num_digits_in_domain`.

### 3.4 Machine Learning Classifier & Live Prediction Demo

All 28 numeric features (zero label-leaking identifiers; `site_id` is excluded prior to training) are assembled via a shared pipeline (`src/feature_pipeline.py`) into `data/training_data.csv` (`src/build_dataset.py`), ensuring zero training-serving skew between offline evaluation and live prediction. Five supervised classifiers (`src/train_model.py`) are evaluated, with **XGBoost** (`n_estimators=250`, `max_depth=5`, `learning_rate=0.08`) selected as the top performer and deployed into `src/predict.py` (CLI) and `src/demo_app.py` (local web dashboard).

---

## 4. Experimental Setup

- **Dataset Collection & Cleaning (`src/collect_urls.py`, `src/download_pages.py`, `src/topup_dataset.py`, `src/topup_phishing.py`):**
  - **Phishing (`label = 1`):** Candidate URLs gathered from OpenPhish, PhishUnt, and Phishing.Database; downloaded with `wget` (plus HTML fallback) and cleaned to remove dead/empty folders and SHA-256 duplicate HTML pages, leaving **632 unique live phishing webpages**.
  - **Legitimate (`label = 0`):** Sampled from the Tranco Top-1M ranking across both high-rank (1–2,500) and mid-rank (5,000–7,500) tiers to mirror the base paper's DS-1/DS-2 difficulty split; cleaned and deduplicated to **460 unique legitimate webpages**.
  - **Total Master Dataset:** **1,092 samples** (`632` phishing, `460` legitimate), `0` missing values, `28` features + `site_id` + `label`.
- **Train/Test Evaluation:** Stratified 80/20 split (`873` training, `219` held-out test: `92` legitimate, `127` phishing) with `random_state=42`, plus 5-fold stratified cross-validation over all 1,092 samples.
- **Software & Hardware:** Python 3.13.0, Google Chrome (headless), Selenium 4.55.0, OpenCV 5.1.0, Tesseract OCR 5.5.4 (`pytesseract` 0.3.13), BeautifulSoup4 4.15.0, scikit-learn 1.10.0, XGBoost 3.4.1, pandas 3.1.2, Matplotlib 3.11.2, Seaborn 0.13.2 on Apple Silicon macOS.

---

## 5. Results and Discussion

### 5.1 Model Performance Comparison

Table 1 summarizes test-set and 5-fold cross-validation performance across all five evaluated models alongside the base paper's benchmark.

| Model / Technique | Test Accuracy (%) | TPR (%) | TNR (%) | 5-Fold CV Accuracy (%) |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 90.87 | 89.76 | 92.39 | 91.12 ± 1.80 |
| Support Vector Machine (SVM) | 89.95 | 89.76 | 90.22 | 90.66 ± 1.91 |
| Extra Trees | 92.24 | 95.28 | 88.04 | 93.59 ± 1.30 |
| Random Forest | 93.15 | 96.06 | 89.13 | 93.86 ± 0.47 |
| **XGBoost (Final Selected)** | **94.52** | **96.85** | **91.30** | **94.32 ± 0.94** |
| Base Paper — Tan et al. (2023) [1] | 98.60 | 99.40 | 97.80 | — |

### 5.2 Confusion Matrix and Visual Comparison

On the 219-sample held-out test set, the final XGBoost model correctly classified **123 of 127 phishing sites** (`TP = 123`, `FN = 4`, **TPR = 96.85%**) and **84 of 92 legitimate sites** (`TN = 84`, `FP = 8`, **TNR = 91.30%**).

![Confusion Matrix](../results/confusion_matrix.png)

*Figure 2: Confusion matrix of the final XGBoost classifier on the held-out test set (N = 219).*

![Model Comparison vs Base Paper](../results/model_comparison.png)

*Figure 3: Comparison of TPR, TNR, and overall accuracy across our five ML classifiers and Tan et al. (2023).*

### 5.3 Feature Importance Analysis

Figure 4 displays the top features ranked by XGBoost feature importance (`results/feature_importance.png`).

![Top Feature Importances](../results/feature_importance.png)

*Figure 4: Top 15 features ranked by XGBoost importance score.*

The highest-impact predictors combine **domain structure** (`num_subdomains`: `0.4061`, `domain_length`: `0.0985`, `num_digits_in_domain`: `0.0528`, `has_hyphen_in_domain`: `0.0359`) with our **registrable-stem & DOM identity upgrades** (`brand_in_subdomain_mismatch`: `0.0834`, `null_link_ratio`: `0.0334`, `exact_stem_match`: `0.0303`, `external_link_ratio`: `0.0196`, `brand_hyphen_spoof`: `0.0179`) and **visual logo features** (`F5_padding`: `0.0211`, `F3_vertical_region`: `0.0146`, `F7_colourfulness`: `0.0138`, `F8_size_score`: `0.0129`, `F4_std_dev`: `0.0127`, `F2_horizontal_pos`: `0.0126`).

### 5.4 Misclassification Analysis

Adding registrable-stem verification and DOM identity features reduced held-out test errors from 17 down to **12** (`results/misclassification_analysis.md`)—specifically eliminating lookalike brand-in-domain failures such as `mirror-google.com` and `play-amazon.site`. Inspecting the remaining 12 errors reveals two primary root causes:

1. **Missing Logo Candidate (11 of 12 errors):** Pages rendered largely as JS-hydrated shells or non-img/non-header graphics (e.g., `cloudflareinsights.com`, `claudeusercontent.com`, `mercadolibre.com.mx`, `bing.com`, `creativecommons.org`, `fedexsv.com`, `tplinkcloud.com`) yielded zero pre-filtered logo candidates (`has_logo_candidate = 0`).
2. **Borderline Visual/Textual Combination (1 of 12 errors):** On `openlibrary.org` (`legit_site_0533`), Tesseract OCR correctly read `Internet Archive logo`, which did not substring-match the separate domain `openlibrary.org`, leading to an identity mismatch false positive.

**Why the remaining gap vs. Tan et al. (2023)?** Tan et al. achieved 98.60% accuracy by querying live search engines to discover canonical brand-domain relationships (e.g., linking `Internet Archive` to `openlibrary.org` or verifying obscure domains via search snippets). Our offline-capable XGBoost pipeline operates without external search APIs and reaches **94.52% accuracy** and **96.85% TPR** solely from local webpage artifacts.

---

## 6. Conclusion and Future Work

We successfully implemented an end-to-end hybrid phishing detection system modeled after Tan et al. (2023), spanning automated dataset collection (1,092 verified webpages), headless Chrome rendering, cascaded `<img>`/`<svg>`/CSS logo extraction, 8 visual logo features, Tesseract OCR, registrable-domain (`eTLD+1`) and DOM identity features, and a live URL prediction CLI and web demo. **XGBoost** achieved **94.52% test accuracy** (**96.85% TPR**, **91.30% TNR**, and **94.32% 5-fold CV accuracy**) with zero external search-engine API dependencies at prediction time.

**Future Work:**
1. **Top-Header Screenshot Crop Fallback:** When no DOM `<img>`/`<svg>`/CSS logo element passes pre-filtering (11 of 12 remaining errors), capture a fixed top-left header crop from the full-page screenshot for OCR and visual scoring.
2. **Local Brand-Entity Knowledge Graph:** Map parent-subsidiary relationships (such as `Internet Archive` → `openlibrary.org`) offline to eliminate multi-brand false positives without live search queries.
3. **Lightweight Logo Embeddings:** Pair the current feature vector with a compact Siamese/CLIP visual similarity embedding against a local reference list of protected brands.

---

## References

[1] C. C. L. Tan, K. L. Chiew, K. S. Yong, Y. Sebastian, J. C. M. Than, and W. K. Tiong, "Hybrid phishing detection using joint visual and textual identity," *Expert Systems with Applications*, vol. 220, p. 119723, 2023.

[2] G. Xiang, J. Hong, C. P. Rose, and L. Cranor, "CANTINA+: A feature-rich machine learning framework for detecting phishing web sites," *ACM Transactions on Information and System Security (TISSEC)*, vol. 14, no. 2, pp. 1–28, 2011.

[3] K. L. Chiew, E. H. Chang, S. N. Sze, and W. K. Tiong, "Utilisation of website logo for phishing detection," *Computers & Security*, vol. 54, pp. 16–26, 2015.

[4] C. L. Tan, K. L. Chiew, K. Wong, and S. N. Sze, "PhishWHO: Phishing webpage detection via identity keywords extraction and target domain name finder," *Decision Support Systems*, vol. 88, pp. 18–27, 2016.

[5] S. Abdelnabi, K. Krombholz, and M. Fritz, "VisualPhishNet: Zero-day phishing website detection by visual similarity," in *Proc. ACM SIGSAC Conf. Computer and Communications Security (CCS)*, 2020, pp. 1681–1698.

[6] Y. Lin, R. Liu, D. M. Divakaran, J. Y. Ng, Q. Z. Chan, Y. Lu, Y. Si, F. Zhang, and J. S. Dong, "Phishpedia: A hybrid deep learning based approach to visually identify phishing webpages," in *Proc. 30th USENIX Security Symposium*, 2021, pp. 3793–3810.

[7] OpenPhish, "OpenPhish Free Community Feed," 2026. Available: https://openphish.com/feed.txt

[8] V. Le Pochat, T. Van Goethem, S. Tajalizadehkhoob, M. Korczyński, and W. Joosen, "Tranco: A research-oriented top sites ranking hardened against manipulation," in *Proc. Network and Distributed System Security Symposium (NDSS)*, 2019.
