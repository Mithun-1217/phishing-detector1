"""
Top up `data/phishing` and `data/legitimate` so both classes reach at least
450 clean, deduplicated downloaded webpages (exceeding the guide's >=400 target)
without re-downloading existing sites.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
import shutil
import subprocess
import zipfile

import requests

from download_pages import WGET_BIN, USER_AGENT, clean_dataset, find_main_html

HEADERS = {"User-Agent": USER_AGENT}


def download_site_fast(url, folder):
    """Fast webpage download with wget + lightweight requests fallback for HTML."""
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
                "--no-check-certificate",
                "--timeout=6",
                "--tries=1",
                "--max-redirect=4",
                "-e",
                "robots=off",
                "-U",
                USER_AGENT,
                "-q",
                "-P",
                folder,
                url,
            ],
            timeout=14,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass

    if find_main_html(folder) is None:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=6, verify=False, allow_redirects=True)
            if resp.status_code < 400 and len(resp.text) > 200:
                low = resp.text[:2048].lower()
                if "<html" in low or "<body" in low or "<!doctype" in low:
                    with open(os.path.join(folder, "index.html"), "w", encoding="utf-8", errors="ignore") as hf:
                        hf.write(resp.text)
        except Exception:
            pass


def next_site_index(directory):
    max_idx = -1
    if os.path.exists(directory):
        for name in os.listdir(directory):
            if name.startswith("site_"):
                try:
                    idx = int(name.split("_", 1)[1])
                    if idx > max_idx:
                        max_idx = idx
                except ValueError:
                    pass
    return max_idx + 1


def download_batch(urls, output_dir, target_kept=450, batch_size=350, max_workers=32):
    current_kept = len([d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))])
    idx = next_site_index(output_dir)
    pos = 0

    while current_kept < target_kept and pos < len(urls):
        chunk = urls[pos : pos + batch_size]
        pos += batch_size
        print(f"[{output_dir}] current={current_kept}/{target_kept}, downloading batch of {len(chunk)}...")

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = []
            for u in chunk:
                if not u.startswith("http"):
                    u = "http://" + u
                folder = os.path.join(output_dir, f"site_{idx:04d}")
                idx += 1
                futs.append(pool.submit(download_site_fast, u, folder))
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception:
                    pass

        current_kept, _, _ = clean_dataset(output_dir)
        print(f"[{output_dir}] after clean: {current_kept}/{target_kept}")
    return current_kept


def fetch_more_phishing_urls(existing_urls, limit=3000):
    seen = set(existing_urls)
    new_urls = []

    sources = [
        "https://openphish.com/feed.txt",
        "https://urlhaus.abuse.ch/downloads/text_online/",
        "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt",
    ]
    for src in sources:
        if len(new_urls) >= limit:
            break
        try:
            resp = requests.get(src, headers=HEADERS, timeout=30)
            if resp.status_code == 200:
                added = 0
                for line in resp.text.splitlines():
                    u = line.strip()
                    if not u or u.startswith("#"):
                        continue
                    if u.startswith("http") and u not in seen:
                        seen.add(u)
                        new_urls.append(u)
                        added += 1
                        if len(new_urls) >= limit:
                            break
                print(f"[Phish source] {src} -> +{added} candidate URLs")
        except Exception as e:
            print(f"[Phish source] {src} error: {e}")
    return new_urls


def fetch_more_legitimate_urls(existing_urls, limit=400):
    seen = set(existing_urls)
    meta_path = "data/legitimate_meta.json"
    tier_map = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}

    resp = requests.get("https://tranco-list.eu/top-1m.csv.zip", headers=HEADERS, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        text_data = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")

    new_urls = []
    for line in text_data.splitlines():
        parts = line.strip().split(",")
        if len(parts) != 2:
            continue
        try:
            rank = int(parts[0])
        except ValueError:
            continue
        domain = parts[1].strip().lower()
        if not domain or "." not in domain:
            continue
        # Sample from ranks 1001..2500 and 6001..7500
        if not ((1001 <= rank <= 2500) or (6001 <= rank <= 7500)):
            continue
        u = f"https://{domain}"
        if u in seen:
            continue
        seen.add(u)
        new_urls.append(u)
        tier = "DS1_1001_2500" if rank <= 2500 else "DS2_6001_7500"
        tier_map[u] = {"rank": rank, "tier": tier}
        if len(new_urls) >= limit:
            break

    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(tier_map, mf, indent=2)
    print(f"[Legit source] +{len(new_urls)} Tranco candidate URLs")
    return new_urls


def main():
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    phish_urls = [u.strip() for u in open("data/phishing_urls.txt", encoding="utf-8") if u.strip()]
    legit_urls = [u.strip() for u in open("data/legitimate_urls.txt", encoding="utf-8") if u.strip()]

    more_legit = fetch_more_legitimate_urls(legit_urls, limit=350)
    if more_legit:
        with open("data/legitimate_urls.txt", "a", encoding="utf-8") as f:
            for u in more_legit:
                f.write(u + "\n")
        download_batch(more_legit, "data/legitimate", target_kept=450, batch_size=150, max_workers=24)

    more_phish = fetch_more_phishing_urls(phish_urls, limit=3500)
    if more_phish:
        with open("data/phishing_urls.txt", "a", encoding="utf-8") as f:
            for u in more_phish:
                f.write(u + "\n")
        download_batch(more_phish, "data/phishing", target_kept=450, batch_size=400, max_workers=32)


if __name__ == "__main__":
    main()
