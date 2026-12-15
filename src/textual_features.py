"""
Phase 6 (Steps 6.1, 6.2 & 6.3): Extract textual keywords, run Tesseract OCR on the
top logo candidate, and compute registrable-domain (eTLD+1) identity & DOM features.
"""

from collections import Counter
import re
import shutil
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from PIL import Image
import pytesseract

# Ensure pytesseract finds Homebrew tesseract even when PATH is minimal
if not shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "are", "from", "not",
    "your", "all", "can", "have", "more", "was", "will", "but", "our", "has",
    "one", "about", "out", "get", "use", "who", "how", "what", "when", "where",
    "which", "their", "they", "been", "were", "there", "also", "into", "than",
    "then", "them", "some", "other", "new", "now", "any", "only", "its", "may",
    "such", "most", "over", "see", "like", "make", "made", "just", "here",
    "http", "https", "www", "com", "org", "net", "html", "htm", "php", "asp",
    "page", "site", "home", "click", "privacy", "policy", "terms", "cookie",
    "cookies", "rights", "reserved", "copyright", "menu", "skip", "content",
    "close", "open", "search", "loading", "please", "wait",
}

MULTI_PART_TLDS = {
    "co.uk", "ac.uk", "org.uk", "gov.uk", "me.uk",
    "com.br", "org.br", "net.br", "gov.br",
    "com.mx", "org.mx", "gob.mx",
    "com.au", "net.au", "org.au", "edu.au",
    "co.jp", "ne.jp", "or.jp",
    "co.in", "org.in", "net.in", "ac.in",
    "com.cn", "net.cn", "org.cn",
    "com.ar", "com.tr", "com.tw", "com.hk", "com.sg", "com.sa", "com.ss",
    "co.za", "co.kr", "co.nz", "co.id", "co.il", "com.ua", "com.pl",
}


def extract_keywords(html_content, top_n=5):
    """
    Extract top-N weighted alphabetic keywords (>=3 chars) from HTML text,
    increasing weight when the word also appears inside <a href> targets or <title>.
    """
    soup = BeautifulSoup(html_content, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    words = re.findall(r"\b[A-Za-z]{3,}\b", text)

    links = [a.get("href", "") for a in soup.find_all("a")]
    link_text = " ".join(links).lower()

    title_text = soup.title.get_text(" ").lower() if soup.title else ""

    scored = Counter()
    for w in words:
        wl = w.lower()
        if wl in STOPWORDS:
            continue
        weight = 2 if wl in link_text else 1
        if wl in title_text:
            weight += 1
        scored[wl] += weight

    return [w for w, _ in scored.most_common(top_n)]


def extract_domain(url_or_domain):
    """Extract normalized hostname (without leading www.) from a URL or domain."""
    val = (url_or_domain or "").strip()
    if not val:
        return ""
    if "://" in val:
        host = urlparse(val).netloc.lower()
    else:
        host = val.split("/")[0].lower()
    host = host.split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    return host


def split_domain_parts(domain):
    """
    Return (subdomains_str, registrable_stem, tld_suffix) for a normalized domain.
    Handles common two-level public suffixes (e.g., co.uk, com.mx, com.br).
    """
    dom = extract_domain(domain)
    parts = [p for p in dom.split(".") if p]
    if len(parts) < 2:
        return "", dom, ""
    if len(parts) >= 3 and ".".join(parts[-2:]) in MULTI_PART_TLDS:
        stem = parts[-3]
        sub = ".".join(parts[:-3])
        suffix = ".".join(parts[-2:])
    else:
        stem = parts[-2]
        sub = ".".join(parts[:-2])
        suffix = parts[-1]
    return sub, stem, suffix


def keyword_url_match_score(keywords, domain):
    """Fraction of extracted keywords that appear in the website's domain name."""
    if not keywords:
        return 0.0
    domain_lower = extract_domain(domain)
    if not domain_lower:
        return 0.0
    matches = sum(1 for k in keywords if k.lower() in domain_lower)
    return float(matches / max(len(keywords), 1))


def exact_stem_match_score(keywords, domain):
    """
    Fraction of extracted keywords that exactly match the registrable domain stem
    (or hyphen-stripped stem), resisting lookalike domains like `mirror-google.com`.
    """
    if not keywords:
        return 0.0
    _, stem, _ = split_domain_parts(domain)
    if not stem:
        return 0.0
    stem_compact = stem.replace("-", "")
    matches = sum(
        1 for k in keywords if k.lower() == stem or k.lower() == stem_compact
    )
    return float(matches / max(len(keywords), 1))


def brand_spoof_indicators(keywords, domain):
    """
    Detect deceptive keyword placement:
      - brand_in_subdomain_mismatch: keyword appears in subdomain but not registrable stem
      - brand_hyphen_spoof: hyphenated stem contains a keyword as a partial token
    """
    sub, stem, _ = split_domain_parts(domain)
    sub_mismatch = 0
    hyphen_spoof = 0
    for k in keywords:
        kl = k.lower()
        if sub and kl in sub and kl != stem:
            sub_mismatch = 1
        if "-" in stem and kl in stem and kl != stem:
            hyphen_spoof = 1
    return sub_mismatch, hyphen_spoof


def extract_dom_identity_features(html_content, domain):
    """Extract leak-free HTML DOM identity and credential-form indicators."""
    soup = BeautifulSoup(html_content, "lxml")
    dom = extract_domain(domain)
    _, stem, _ = split_domain_parts(dom)

    # Title alignment
    title = soup.title.get_text(" ") if soup.title else ""
    title_words = [
        w.lower()
        for w in re.findall(r"\b[A-Za-z]{3,}\b", title)
        if w.lower() not in STOPWORDS
    ]
    if title_words and dom:
        title_dom_match = sum(1 for w in title_words if w in dom) / len(title_words)
        title_exact_stem = sum(1 for w in title_words if w == stem) / len(title_words)
    else:
        title_dom_match = 0.0
        title_exact_stem = 0.0

    # Password form & external form action checks
    has_pw = 1 if soup.find("input", attrs={"type": re.compile(r"password", re.I)}) else 0
    ext_forms = 0
    for form in soup.find_all("form"):
        action = (form.get("action") or "").strip()
        if action.startswith(("http://", "https://")):
            act_dom = extract_domain(action)
            if act_dom and dom and act_dom != dom and not act_dom.endswith("." + dom):
                ext_forms += 1

    # Link destination consistency (phishing pages often have many '#' or external brand links)
    anchors = soup.find_all("a")
    total_links = len(anchors)
    ext_links = 0
    null_links = 0
    for a in anchors:
        href = (a.get("href") or "").strip().lower()
        if not href or href == "#" or href.startswith("javascript:"):
            null_links += 1
        elif href.startswith(("http://", "https://")):
            h_dom = extract_domain(href)
            if h_dom and dom and h_dom != dom and not h_dom.endswith("." + dom):
                ext_links += 1

    ext_link_ratio = (ext_links / total_links) if total_links else 0.0
    null_link_ratio = (null_links / total_links) if total_links else 0.0

    return {
        "title_domain_match": float(title_dom_match),
        "title_exact_stem_match": float(title_exact_stem),
        "has_password_input": int(has_pw),
        "external_form_actions": int(ext_forms),
        "external_link_ratio": float(ext_link_ratio),
        "null_link_ratio": float(null_link_ratio),
    }


def ocr_logo_text(cv2_image):
    """Run Tesseract OCR on an OpenCV BGR logo image and return cleaned text."""
    if cv2_image is None or cv2_image.size == 0:
        return ""
    try:
        rgb = cv2_image[:, :, ::-1]
        pil_img = Image.fromarray(rgb)
        w, h = pil_img.size
        if w < 160 or h < 60:
            scale = max(2, int(180 / max(w, 1)))
            pil_img = pil_img.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
        text = pytesseract.image_to_string(pil_img, config="--psm 6")
        return re.sub(r"\s+", " ", text).strip()
    except Exception:
        return ""


def ocr_domain_match_score(ocr_text, domain):
    """Check whether alphabetic tokens detected in the logo OCR match the domain."""
    domain_lower = extract_domain(domain)
    if not ocr_text or not domain_lower:
        return 0.0
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", ocr_text)]
    if not tokens:
        return 0.0
    matches = sum(1 for t in tokens if t in domain_lower)
    return float(matches / len(tokens))
