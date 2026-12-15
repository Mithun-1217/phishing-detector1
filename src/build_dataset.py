"""
Phase 7 (Steps 7.1, 7.2 & 7.3): Build the master training dataset CSV (`data/training_data.csv`)
using the shared `feature_pipeline.py` extractor across all downloaded sites.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import threading

import pandas as pd

from browser_utils import get_driver
from download_pages import find_main_html
from feature_pipeline import extract_page_features

_thread_local = threading.local()
_drivers = []
_drivers_lock = threading.Lock()


def get_thread_driver():
    if not hasattr(_thread_local, "driver"):
        drv = get_driver(page_load_timeout=12)
        _thread_local.driver = drv
        with _drivers_lock:
            _drivers.append(drv)
    return _thread_local.driver


def process_single_site(task):
    site_id, site_dir, label, tier_info = task
    html_path = find_main_html(site_dir)
    if not html_path:
        return None

    url_file = os.path.join(site_dir, "url.txt")
    url = ""
    if os.path.exists(url_file):
        with open(url_file, encoding="utf-8", errors="ignore") as uf:
            url = uf.read().strip()

    with open(html_path, encoding="utf-8", errors="ignore") as hf:
        html_content = hf.read()

    driver = get_thread_driver()
    screenshot_path = os.path.join("screenshots", f"{site_id}.png")

    try:
        feats, meta = extract_page_features(
            driver=driver,
            render_target=html_path,
            page_url=url,
            html_content=html_content,
            screenshot_path=screenshot_path,
            overwrite_screenshot=False,
            wait_seconds=0.1,
        )
    except Exception:
        try:
            driver.quit()
        except Exception:
            pass
        if hasattr(_thread_local, "driver"):
            delattr(_thread_local, "driver")
        feats, meta = extract_page_features(
            driver=get_thread_driver(),
            render_target=html_path,
            page_url=url,
            html_content=html_content,
            screenshot_path=screenshot_path,
            overwrite_screenshot=False,
            wait_seconds=0.1,
        )

    row = {"site_id": site_id, **feats, "label": int(label)}
    meta["site_id"] = site_id
    meta["label"] = int(label)
    meta["tier"] = tier_info.get("tier", "phishing" if label == 1 else "legitimate")
    meta["rank"] = tier_info.get("rank")
    return row, meta


def build_dataset(max_workers=6):
    legit_meta = {}
    legit_meta_path = "data/legitimate_meta.json"
    if os.path.exists(legit_meta_path):
        with open(legit_meta_path, encoding="utf-8") as mf:
            legit_meta = json.load(mf)

    tasks = []
    for base_dir, label, prefix in (
        ("data/phishing", 1, "phish"),
        ("data/legitimate", 0, "legit"),
    ):
        if not os.path.exists(base_dir):
            continue
        for name in sorted(os.listdir(base_dir)):
            site_dir = os.path.join(base_dir, name)
            if not os.path.isdir(site_dir):
                continue
            url_file = os.path.join(site_dir, "url.txt")
            url = (
                open(url_file, encoding="utf-8", errors="ignore").read().strip()
                if os.path.exists(url_file)
                else ""
            )
            tier_info = legit_meta.get(url, {})
            site_id = f"{prefix}_{name}"
            tasks.append((site_id, site_dir, label, tier_info))

    print(f"Building dataset for {len(tasks)} sites with {max_workers} browser workers...")
    all_rows = []
    all_meta = {}
    done = 0

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(process_single_site, t) for t in tasks]
            for fut in as_completed(futures):
                done += 1
                try:
                    res = fut.result()
                    if res is not None:
                        row, meta = res
                        all_rows.append(row)
                        all_meta[meta["site_id"]] = meta
                except Exception as e:
                    print(f"  Error processing site: {e}")
                if done % 100 == 0 or done == len(tasks):
                    print(f"  Processed {done}/{len(tasks)} sites (valid rows={len(all_rows)})")
    finally:
        for drv in _drivers:
            try:
                drv.quit()
            except Exception:
                pass

    df = pd.DataFrame(all_rows).sort_values("site_id").reset_index(drop=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    df.to_csv("data/training_data.csv", index=False)
    with open("results/site_metadata.json", "w", encoding="utf-8") as mf:
        json.dump(all_meta, mf, indent=2)

    # Step 7.3 Sanity check
    print("\n=== Dataset Sanity Check ===")
    print("Shape:", df.shape)
    print("Label counts:\n", df["label"].value_counts())
    print("Missing values total:", int(df.isna().sum().sum()))
    print("Logo candidate coverage:", f"{df['has_logo_candidate'].mean() * 100:.1f}%")


if __name__ == "__main__":
    build_dataset(max_workers=6)
