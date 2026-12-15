"""
Phase 5 (Steps 5.1 & 5.2): Compute the 8 visual features and apply pre-filtering rules
from Tan et al. (2023), Section 3.1.2.
"""

import base64
from io import BytesIO
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
from PIL import Image
import requests


def load_image(src_url, fallback_png_bytes=None):
    """
    Load an image as an OpenCV BGR array from:
      - file:// local paths
      - data:image/...;base64,... URIs
      - http(s):// URLs
      - fallback rendered element PNG bytes (handles SVG / CSS-styled images)
    """
    if src_url:
        try:
            if src_url.startswith("data:image"):
                if "base64," in src_url:
                    b64_data = src_url.split("base64,", 1)[1]
                    raw = base64.b64decode(b64_data)
                    img = Image.open(BytesIO(raw)).convert("RGB")
                    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            elif src_url.startswith("file://"):
                parsed = urlparse(src_url)
                local_path = unquote(parsed.path)
                img = Image.open(local_path).convert("RGB")
                return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            elif src_url.startswith(("http://", "https://")):
                resp = requests.get(src_url, timeout=4)
                if resp.status_code == 200:
                    img = Image.open(BytesIO(resp.content)).convert("RGB")
                    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception:
            pass

    if fallback_png_bytes:
        try:
            img = Image.open(BytesIO(fallback_png_bytes)).convert("RGB")
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None

    return None


def passes_prefilter(candidate):
    """
    Step 5.2 pre-filtering rules (Tan et al. 2023, Section 3.1.2):
      - width <= 10px or height <= 10px -> skip
      - width > 1/3 of viewport width -> skip
      - height > 1/3 of viewport height -> skip
      - extreme aspect ratio (w/h > 15 or h/w > 2) -> skip
    """
    w = candidate["width"]
    h = candidate["height"]
    vw = candidate["viewport_w"]
    vh = candidate["viewport_h"]

    if w <= 10 or h <= 10:
        return False
    if vw > 0 and w > (vw / 3.0):
        return False
    if vh > 0 and h > (vh / 3.0):
        return False
    if (w / h) > 15.0 or (h / w) > 2.0:
        return False
    return True


def compute_padding(gray_img):
    """Compute fraction of near-zero-variance columns in a grayscale image."""
    h, w = gray_img.shape
    if w == 0 or h == 0:
        return 0.0
    col_std = np.std(gray_img, axis=0)
    zero_cols = np.sum(col_std < 2)
    return float(zero_cols / w)


def compute_visual_features(image, x, y, width, height, vw, vh):
    """
    Compute the 8 visual features (F1-F8) for a logo candidate:
      F1_vertical_pos, F2_horizontal_pos, F3_vertical_region,
      F4_std_dev, F5_padding, F6_dim_ratio, F7_colourfulness, F8_size_score
    """
    f = {}
    f["F1_vertical_pos"] = float(y / vh) if vh else 0.0
    f["F2_horizontal_pos"] = float(x / vw) if vw else 0.0
    f["F3_vertical_region"] = 0 if y < vh / 2 else 1

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    f["F4_std_dev"] = float(np.std(gray))

    ratio_hw = height / width if width else 0.0
    f["F6_dim_ratio"] = float(abs(1.0 - ratio_hw))

    b, g, r = cv2.split(image.astype("float64"))
    rg = np.absolute(r - g)
    yb = np.absolute(0.5 * (r + g) - b)
    f["F7_colourfulness"] = float(np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2))

    area = width * height
    min_area = 15 * 15
    f["F8_size_score"] = float(abs((area / min_area) - 1.0))

    f["F5_padding"] = compute_padding(gray)
    return f


def not_logo_like_score(features):
    """
    Heuristic "not-logo-like" penalty score (lower is more logo-like).
    Favors candidates in the upper header region, with non-trivial contrast,
    low excessive padding, and brand-logo proportions (penalizing tiny <30x30 UI icons).
    """
    score = 0.0
    # Position: logos usually appear near the top of the page (upper half)
    score += 3.0 * features["F1_vertical_pos"]
    score += 0.6 * features["F2_horizontal_pos"]
    score += 2.0 * features["F3_vertical_region"]

    # Too flat/blank images are unlikely to be logos
    if features["F4_std_dev"] < 5.0:
        score += 3.0

    # Excessive horizontal blank padding
    score += 1.5 * features["F5_padding"]

    # Extreme dimension distortion
    score += 0.4 * min(features["F6_dim_ratio"], 3.0)

    # Tiny icons (< ~30x30, i.e., F8_size_score < 3.0) are often UI icons (search/menu)
    if features["F8_size_score"] < 3.0:
        score += 1.8

    # Gentle penalty for huge hero banners
    score += 0.004 * min(features["F8_size_score"], 200.0)
    return float(score)
