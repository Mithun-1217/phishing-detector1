"""
Phase 4 (Steps 4.2 & 4.4): Extract logo candidate <img>, fallback <svg>, and
fallback CSS background-image elements from rendered HTML pages.
Supports both local file paths and live http(s):// URLs.
"""

import os
import time

from visual_features import passes_prefilter


def _extract_from_elements(elements, viewport_w, viewport_h, is_svg=False, capture_element_png=True):
    candidates = []
    for el in elements:
        try:
            loc = el.location
            size = el.size
            if (
                size["width"] > 10
                and size["height"] > 10
                and 0 <= loc["y"] < viewport_h
                and 0 <= loc["x"] < viewport_w
            ):
                src = "" if is_svg else (el.get_attribute("src") or "")
                alt = (el.get_attribute("aria-label") if is_svg else el.get_attribute("alt")) or ""
                cand = {
                    "src": src,
                    "alt": alt.strip(),
                    "x": float(loc["x"]),
                    "y": float(loc["y"]),
                    "width": float(size["width"]),
                    "height": float(size["height"]),
                    "viewport_w": float(viewport_w),
                    "viewport_h": float(viewport_h),
                }
                if capture_element_png:
                    # Defer element PNG capture unless needed (e.g., SVG / CSS / remote)
                    cand["_element"] = el
                candidates.append(cand)
        except Exception:
            continue
    return candidates


def _extract_css_bg_candidates(driver, viewport_w, viewport_h):
    """Find visible header/logo elements styled with CSS background-image."""
    script = """
    const els = document.querySelectorAll('header a, header div, header span, nav a, nav div, a.logo, div.logo, span.logo, [class*="logo"], [id*="logo"]');
    const out = [];
    for (const el of els) {
      if (out.length >= 10) break;
      const style = window.getComputedStyle(el);
      const bg = style.backgroundImage || '';
      if (!bg || bg === 'none' || !bg.includes('url(')) continue;
      const r = el.getBoundingClientRect();
      if (r.width > 10 && r.height > 10 && r.top >= 0 && r.top < window.innerHeight && r.left >= 0 && r.left < window.innerWidth) {
        out.push([el, r.left, r.top, r.width, r.height, el.getAttribute('aria-label') || el.textContent || '']);
      }
    }
    return out;
    """
    candidates = []
    try:
        hits = driver.execute_script(script) or []
        for el, x, y, w, h, label in hits:
            cand = {
                "src": "",
                "alt": (label or "").strip()[:80],
                "x": float(x),
                "y": float(y),
                "width": float(w),
                "height": float(h),
                "viewport_w": float(viewport_w),
                "viewport_h": float(viewport_h),
                "_element": el,
            }
            candidates.append(cand)
    except Exception:
        pass
    return candidates


def capture_candidate_png(cand):
    """Lazily capture rendered PNG bytes for a candidate element if needed."""
    if cand.get("png_bytes") is not None:
        return cand["png_bytes"]
    el = cand.get("_element")
    if el is None:
        return None
    try:
        png = el.screenshot_as_png
        cand["png_bytes"] = png
        return png
    except Exception:
        return None


def get_image_candidates(driver, target_path_or_url, capture_element_png=True, wait_seconds=0.15):
    """
    Load a local HTML file path or http(s):// URL in headless Chrome and return
    candidate logo elements within the initial viewport.
    Cascade: <img> -> <svg> -> CSS background-image (when prior tier yields zero
    post-prefilter candidates).
    """
    if target_path_or_url.startswith(("http://", "https://", "file://")):
        driver.get(target_path_or_url)
    else:
        abs_path = os.path.abspath(target_path_or_url)
        driver.get(f"file://{abs_path}")

    if wait_seconds > 0:
        time.sleep(wait_seconds)

    viewport_w = driver.execute_script("return window.innerWidth") or 1366
    viewport_h = driver.execute_script("return window.innerHeight") or 768

    images = driver.find_elements("tag name", "img")[:60]
    candidates = _extract_from_elements(
        images, viewport_w, viewport_h, is_svg=False, capture_element_png=capture_element_png
    )
    valid = [c for c in candidates if passes_prefilter(c)]

    if not valid:
        svgs = driver.find_elements("tag name", "svg")[:25]
        svg_cands = _extract_from_elements(
            svgs, viewport_w, viewport_h, is_svg=True, capture_element_png=capture_element_png
        )
        svg_valid = [c for c in svg_cands if passes_prefilter(c)]
        if svg_valid:
            candidates = svg_cands
            valid = svg_valid

    if not valid:
        bg_cands = _extract_css_bg_candidates(driver, viewport_w, viewport_h)
        bg_valid = [c for c in bg_cands if passes_prefilter(c)]
        if bg_valid:
            candidates = bg_cands

    return candidates


def save_page_screenshot(driver, out_path):
    """Save a screenshot of the currently loaded page."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    driver.save_screenshot(out_path)
