"""
Phase 3 (Steps 3.3 & 3.4): Download full webpages using wget and clean up failed/duplicate downloads.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
import shutil
import subprocess

WGET_BIN = shutil.which("wget") or "/opt/homebrew/bin/wget"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def download_site(url, folder):
    """Download a single webpage and its page requisites into `folder`."""
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "url.txt"), "w", encoding="utf-8") as uf:
        uf.write(url.strip() + "\n")

    try:
        subprocess.run(
            [
                WGET_BIN,
                "--page-requisites",
                "--convert-links",
                "--adjust-extension",
                "--span-hosts",
                "--no-check-certificate",
                "--timeout=10",
                "--tries=2",
                "--max-redirect=5",
                "-e",
                "robots=off",
                "-U",
                USER_AGENT,
                "-q",
                "-P",
                folder,
                url,
            ],
            timeout=25,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def find_main_html(site_dir):
    """Locate the primary HTML file inside a downloaded site directory."""
    candidates = []
    for root, _, files in os.walk(site_dir):
        for fname in files:
            low = fname.lower()
            if low.endswith((".html", ".htm")):
                fpath = os.path.join(root, fname)
                size = os.path.getsize(fpath)
                if size > 100:
                    # Prefer index.html and shallowest paths
                    depth = root[len(site_dir) :].count(os.sep)
                    is_index = 0 if low.startswith("index.") else 1
                    candidates.append((depth, is_index, -size, fpath))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][3]


def download_list(filepath, output_dir, max_workers=16):
    """Concurrently download all URLs in `filepath` into `output_dir/site_XXXX`."""
    with open(filepath, encoding="utf-8") as f:
        urls = [u.strip() for u in f if u.strip()]

    total = len(urls)
    print(f"Downloading {total} URLs from {filepath} -> {output_dir} (workers={max_workers})")

    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {}
        for i, url in enumerate(urls):
            if not url.startswith("http"):
                url = "http://" + url
            folder = os.path.join(output_dir, f"site_{i:04d}")
            futures[pool.submit(download_site, url, folder)] = (i, url)

        for fut in as_completed(futures):
            completed += 1
            if completed % 100 == 0 or completed == total:
                print(f"  [{output_dir}] {completed}/{total} attempted")


def clean_dataset(output_dir, min_html_bytes=200):
    """
    Step 3.4: Remove empty/failed folders and exact duplicate HTML pages.
    Returns (kept_count, failed_removed, dup_removed).
    """
    if not os.path.exists(output_dir):
        return 0, 0, 0

    seen_hashes = set()
    kept = 0
    failed_removed = 0
    dup_removed = 0

    for name in sorted(os.listdir(output_dir)):
        site_dir = os.path.join(output_dir, name)
        if not os.path.isdir(site_dir):
            continue

        html_path = find_main_html(site_dir)
        if html_path is None or os.path.getsize(html_path) < min_html_bytes:
            shutil.rmtree(site_dir, ignore_errors=True)
            failed_removed += 1
            continue

        try:
            with open(html_path, "rb") as hf:
                content = hf.read()
            # Filter out tiny error/stub pages with no HTML structure
            low_sample = content[:2048].lower()
            if b"<html" not in low_sample and b"<body" not in low_sample and b"<!doctype" not in low_sample:
                shutil.rmtree(site_dir, ignore_errors=True)
                failed_removed += 1
                continue

            digest = hashlib.sha256(content).hexdigest()
            if digest in seen_hashes:
                shutil.rmtree(site_dir, ignore_errors=True)
                dup_removed += 1
                continue
            seen_hashes.add(digest)
            kept += 1
        except Exception:
            shutil.rmtree(site_dir, ignore_errors=True)
            failed_removed += 1

    print(
        f"[Clean {output_dir}] kept={kept}, failed_removed={failed_removed}, "
        f"duplicates_removed={dup_removed}"
    )
    return kept, failed_removed, dup_removed


if __name__ == "__main__":
    download_list("data/phishing_urls.txt", "data/phishing", max_workers=16)
    clean_dataset("data/phishing")
    download_list("data/legitimate_urls.txt", "data/legitimate", max_workers=16)
    clean_dataset("data/legitimate")
