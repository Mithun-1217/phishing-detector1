"""
Shared feature extraction pipeline used by both offline training (`build_dataset.py`)
and live URL prediction (`predict.py`) to guarantee zero training-serving skew.
"""

import os
import re

import cv2

from logo_candidates import (
    capture_candidate_png,
    get_image_candidates,
    save_page_screenshot,
)
from textual_features import (
    STOPWORDS,
    brand_spoof_indicators,
    exact_stem_match_score,
    extract_domain,
    extract_dom_identity_features,
    extract_keywords,
    keyword_url_match_score,
    ocr_domain_match_score,
    ocr_logo_text,
    split_domain_parts,
)
from visual_features import (
    compute_visual_features,
    load_image,
    not_logo_like_score,
    passes_prefilter,
)

FEATURE_COLUMNS = [
    "F1_vertical_pos",
    "F2_horizontal_pos",
    "F3_vertical_region",
    "F4_std_dev",
    "F5_padding",
    "F6_dim_ratio",
    "F7_colourfulness",
    "F8_size_score",
    "not_logo_score",
    "keyword_url_match",
    "exact_stem_match",
    "brand_in_subdomain_mismatch",
    "brand_hyphen_spoof",
    "ocr_domain_match",
    "ocr_has_text",
    "alt_domain_match",
    "title_domain_match",
    "title_exact_stem_match",
    "has_password_input",
    "external_form_actions",
    "external_link_ratio",
    "null_link_ratio",
    "num_candidates",
    "has_logo_candidate",
    "domain_length",
    "num_subdomains",
    "has_hyphen_in_domain",
    "num_digits_in_domain",
]


def extract_page_features(
    driver,
    render_target,
    page_url,
    html_content=None,
    screenshot_path=None,
    overwrite_screenshot=False,
    logo_out_path=None,
    wait_seconds=0.15,
):
    """
    Render `render_target` (local HTML path or live http(s) URL) in headless Chrome
    and extract the joint visual, OCR, textual, and DOM identity feature vector.
    Returns (features_dict, meta_dict).
    """
    domain = extract_domain(page_url)
    raw_candidates = []

    try:
        try:
            raw_candidates = get_image_candidates(
                driver, render_target, capture_element_png=True, wait_seconds=wait_seconds
            )
        except Exception:
            try:
                driver.execute_script("window.stop();")
            except Exception:
                pass
            raw_candidates = []
        if screenshot_path and (overwrite_screenshot or not os.path.exists(screenshot_path)):
            save_page_screenshot(driver, screenshot_path)
        if html_content is None:
            html_content = driver.page_source or ""
    except Exception:
        raw_candidates = []
        if html_content is None:
            html_content = ""

    # Textual & DOM features
    keywords = extract_keywords(html_content, top_n=5)
    kw_match = keyword_url_match_score(keywords, domain)
    stem_match = exact_stem_match_score(keywords, domain)
    sub_mismatch, hyphen_spoof = brand_spoof_indicators(keywords, domain)
    dom_feats = extract_dom_identity_features(html_content, domain)

    # Visual candidate filtering & scoring
    filtered = [c for c in raw_candidates if passes_prefilter(c)]
    scored_candidates = []
    for c in filtered:
        img = load_image(c["src"], fallback_png_bytes=None)
        if img is None:
            png = capture_candidate_png(c)
            if png:
                img = load_image("", fallback_png_bytes=png)
        if img is None:
            continue
        feats = compute_visual_features(
            img, c["x"], c["y"], c["width"], c["height"], c["viewport_w"], c["viewport_h"]
        )
        n_score = not_logo_like_score(feats)
        scored_candidates.append((n_score, c, img, feats))

    scored_candidates.sort(key=lambda item: item[0])

    if scored_candidates:
        best_n_score, best_cand, best_img, best_feats = scored_candidates[0]
        if logo_out_path:
            os.makedirs(os.path.dirname(logo_out_path), exist_ok=True)
            cv2.imwrite(logo_out_path, best_img)
        ocr_text = ocr_logo_text(best_img)
        ocr_match = ocr_domain_match_score(ocr_text, domain)
        ocr_has_text = 1 if len(re.findall(r"[A-Za-z]{2,}", ocr_text)) > 0 else 0
        alt_tokens = [
            w.lower()
            for w in re.findall(r"[A-Za-z]{3,}", best_cand.get("alt", ""))
            if w.lower() not in STOPWORDS
        ]
        alt_match = 1 if (domain and any(t in domain for t in alt_tokens)) else 0
        has_logo = 1
    else:
        best_n_score = 10.0
        best_feats = {
            "F1_vertical_pos": 0.0,
            "F2_horizontal_pos": 0.0,
            "F3_vertical_region": 1,
            "F4_std_dev": 0.0,
            "F5_padding": 1.0,
            "F6_dim_ratio": 1.0,
            "F7_colourfulness": 0.0,
            "F8_size_score": 0.0,
        }
        ocr_text = ""
        ocr_match = 0.0
        ocr_has_text = 0
        alt_match = 0
        has_logo = 0

    sub_str, stem_str, suffix_str = split_domain_parts(domain)
    num_subdomains = len([p for p in sub_str.split(".") if p]) if sub_str else 0

    features = {
        "F1_vertical_pos": best_feats["F1_vertical_pos"],
        "F2_horizontal_pos": best_feats["F2_horizontal_pos"],
        "F3_vertical_region": best_feats["F3_vertical_region"],
        "F4_std_dev": best_feats["F4_std_dev"],
        "F5_padding": best_feats["F5_padding"],
        "F6_dim_ratio": best_feats["F6_dim_ratio"],
        "F7_colourfulness": best_feats["F7_colourfulness"],
        "F8_size_score": best_feats["F8_size_score"],
        "not_logo_score": best_n_score,
        "keyword_url_match": kw_match,
        "exact_stem_match": stem_match,
        "brand_in_subdomain_mismatch": sub_mismatch,
        "brand_hyphen_spoof": hyphen_spoof,
        "ocr_domain_match": ocr_match,
        "ocr_has_text": ocr_has_text,
        "alt_domain_match": alt_match,
        "title_domain_match": dom_feats["title_domain_match"],
        "title_exact_stem_match": dom_feats["title_exact_stem_match"],
        "has_password_input": dom_feats["has_password_input"],
        "external_form_actions": dom_feats["external_form_actions"],
        "external_link_ratio": dom_feats["external_link_ratio"],
        "null_link_ratio": dom_feats["null_link_ratio"],
        "num_candidates": len(scored_candidates),
        "has_logo_candidate": has_logo,
        "domain_length": len(domain),
        "num_subdomains": num_subdomains,
        "has_hyphen_in_domain": 1 if "-" in domain else 0,
        "num_digits_in_domain": sum(ch.isdigit() for ch in domain),
    }

    meta = {
        "url": page_url,
        "domain": domain,
        "registrable_stem": stem_str,
        "tld_suffix": suffix_str,
        "keywords": keywords,
        "ocr_text": ocr_text,
        "has_logo_candidate": has_logo,
        "num_raw_candidates": len(raw_candidates),
        "num_valid_candidates": len(scored_candidates),
        "screenshot_path": screenshot_path,
        "logo_path": logo_out_path if has_logo and logo_out_path else None,
    }
    return features, meta
