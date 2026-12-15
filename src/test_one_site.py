"""
Phase 4 (Step 4.3): Test browser automation, logo candidate extraction,
visual features, textual keywords, and OCR on ONE downloaded website first.
"""

import os
import sys

from browser_utils import get_driver
from download_pages import find_main_html
from logo_candidates import (
    capture_candidate_png,
    get_image_candidates,
    save_page_screenshot,
)
from textual_features import (
    extract_domain,
    extract_keywords,
    keyword_url_match_score,
    ocr_logo_text,
)
from visual_features import (
    compute_visual_features,
    load_image,
    not_logo_like_score,
    passes_prefilter,
)


def test_site(site_dir):
    html_path = find_main_html(site_dir)
    if not html_path:
        print(f"No HTML found in {site_dir}")
        return

    url_file = os.path.join(site_dir, "url.txt")
    url = open(url_file, encoding="utf-8").read().strip() if os.path.exists(url_file) else ""
    domain = extract_domain(url)
    print(f"Testing site: {site_dir}")
    print(f"URL: {url} | Domain: {domain}")
    print(f"HTML: {html_path}")

    driver = get_driver()
    try:
        candidates = get_image_candidates(driver, html_path)
        print(f"Raw viewport <img> candidates: {len(candidates)}")

        filtered = [c for c in candidates if passes_prefilter(c)]
        print(f"Pre-filtered candidates: {len(filtered)}")

        best = None
        best_score = float("inf")
        for idx, c in enumerate(filtered):
            img = load_image(c["src"], fallback_png_bytes=None)
            if img is None:
                img = load_image("", fallback_png_bytes=capture_candidate_png(c))
            if img is None:
                continue
            feats = compute_visual_features(
                img, c["x"], c["y"], c["width"], c["height"], c["viewport_w"], c["viewport_h"]
            )
            score = not_logo_like_score(feats)
            print(
                f"  Candidate {idx}: size={c['width']:.0f}x{c['height']:.0f} "
                f"pos=({c['x']:.0f},{c['y']:.0f}) not_logo_score={score:.3f}"
            )
            if score < best_score:
                best_score = score
                best = (c, img, feats)

        if best:
            c, img, feats = best
            ocr = ocr_logo_text(img)
            print("Top logo features:", feats)
            print("Top logo OCR text:", repr(ocr))
        else:
            print("No loadable logo candidate passed pre-filtering.")

        html_content = open(html_path, encoding="utf-8", errors="ignore").read()
        kws = extract_keywords(html_content)
        print("Top keywords:", kws)
        print("Keyword-URL match score:", keyword_url_match_score(kws, domain))

        site_id = os.path.basename(site_dir.rstrip("/"))
        save_page_screenshot(driver, os.path.join("screenshots", f"test_{site_id}.png"))
        print(f"Saved test screenshot to screenshots/test_{site_id}.png")
    finally:
        driver.quit()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    if not target:
        for folder in ("data/legitimate", "data/phishing"):
            if os.path.exists(folder):
                subs = sorted(
                    os.path.join(folder, d)
                    for d in os.listdir(folder)
                    if os.path.isdir(os.path.join(folder, d))
                )
                if subs:
                    target = subs[0]
                    break
    if not target:
        print("No downloaded site directories found yet.")
        sys.exit(1)
    test_site(target)
