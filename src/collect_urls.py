"""
Phase 3 (Steps 3.1 & 3.2): Collect phishing and legitimate website URLs.

- Phishing URLs (~600-800 candidate URLs) are fetched from OpenPhish's free feed,
  PhishTank (if accessible), and supplemented if needed from active public feeds
  (PhishStats / Phishing.Database) so that >= 400 live sites remain after download.
- Legitimate URLs (~750 URLs) are fetched from the Tranco Top-1M list:
  ~500 from ranks 1..1,000 (high-ranked, DS-1 style) and ~250 from ranks
  5,000..6,000 (lower-ranked, DS-2 style).
"""

import csv
import io
import json
import os
import zipfile
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


def fetch_openphish(limit=600):
    urls = []
    try:
        resp = requests.get("https://openphish.com/feed.txt", headers=HEADERS, timeout=20)
        if resp.status_code == 200:
            for line in resp.text.splitlines():
                u = line.strip()
                if u.startswith("http"):
                    urls.append(u)
                    if len(urls) >= limit:
                        break
        print(f"[OpenPhish] Fetched {len(urls)} URLs (status={resp.status_code})")
    except Exception as e:
        print(f"[OpenPhish] Error: {e}")
    return urls


def fetch_phishtank(limit=400):
    urls = []
    try:
        resp = requests.get(
            "http://data.phishtank.com/data/online-valid.csv",
            headers=HEADERS,
            timeout=25,
        )
        if resp.status_code == 200 and "url" in resp.text[:200].lower():
            reader = csv.DictReader(io.StringIO(resp.text))
            for row in reader:
                u = (row.get("url") or "").strip()
                if u.startswith("http"):
                    urls.append(u)
                    if len(urls) >= limit:
                        break
        print(f"[PhishTank] Fetched {len(urls)} URLs (status={resp.status_code})")
    except Exception as e:
        print(f"[PhishTank] Error: {e}")
    return urls


def fetch_phishstats(limit=500):
    urls = []
    try:
        resp = requests.get(
            "https://phishstats.info/phish_score.csv",
            headers=HEADERS,
            timeout=25,
        )
        if resp.status_code == 200:
            for line in resp.text.splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = list(csv.reader([line]))[0]
                if len(parts) >= 3:
                    u = parts[2].strip()
                    if u.startswith("http"):
                        urls.append(u)
                        if len(urls) >= limit:
                            break
        print(f"[PhishStats] Fetched {len(urls)} URLs (status={resp.status_code})")
    except Exception as e:
        print(f"[PhishStats] Error: {e}")
    return urls


def fetch_phishing_database(limit=600):
    urls = []
    try:
        resp = requests.get(
            "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt",
            headers=HEADERS,
            timeout=30,
        )
        if resp.status_code == 200:
            for line in resp.text.splitlines():
                u = line.strip()
                if u.startswith("http"):
                    urls.append(u)
                    if len(urls) >= limit:
                        break
        print(f"[Phishing.Database] Fetched {len(urls)} URLs (status={resp.status_code})")
    except Exception as e:
        print(f"[Phishing.Database] Error: {e}")
    return urls


def collect_phishing_urls(output_path="data/phishing_urls.txt", target_count=850):
    seen = set()
    collected = []

    for fetcher in (fetch_openphish, fetch_phishtank, fetch_phishstats, fetch_phishing_database):
        if len(collected) >= target_count:
            break
        for u in fetcher(limit=target_count):
            if u not in seen:
                seen.add(u)
                collected.append(u)
                if len(collected) >= target_count:
                    break

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for u in collected:
            f.write(u + "\n")
    print(f"Saved {len(collected)} phishing URLs to {output_path}")
    return collected


def collect_legitimate_urls(
    output_path="data/legitimate_urls.txt",
    meta_path="data/legitimate_meta.json",
    top_count=500,
    mid_count=250,
):
    """
    Download Tranco top-1m list and sample:
      - top_count (~500) from ranks 1..1,000
      - mid_count (~250) from ranks 5,000..6,000
    """
    print("[Tranco] Downloading latest Tranco top-1m list...")
    zip_bytes = None
    for url in (
        "https://tranco-list.eu/top-1m.csv.zip",
    ):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=60)
            if resp.status_code == 200 and len(resp.content) > 10000:
                zip_bytes = resp.content
                break
        except Exception as e:
            print(f"[Tranco] Failed {url}: {e}")

    if zip_bytes is None:
        # Try API endpoint to get latest list ID
        meta = requests.get(
            "https://tranco-list.eu/api/lists/date/latest", headers=HEADERS, timeout=20
        ).json()
        list_id = meta["list_id"]
        dl_url = f"https://tranco-list.eu/download/{list_id}/1000000"
        resp = requests.get(dl_url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        text_data = resp.text
    else:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_name = zf.namelist()[0]
            text_data = zf.read(csv_name).decode("utf-8", errors="ignore")

    top_urls = []
    mid_urls = []
    tier_map = {}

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
        full_url = f"https://{domain}"
        if 1 <= rank <= 1000 and len(top_urls) < top_count:
            top_urls.append(full_url)
            tier_map[full_url] = {"rank": rank, "tier": "DS1_top1000"}
        elif 5000 <= rank <= 6000 and len(mid_urls) < mid_count:
            mid_urls.append(full_url)
            tier_map[full_url] = {"rank": rank, "tier": "DS2_5000_6000"}
        if len(top_urls) >= top_count and len(mid_urls) >= mid_count:
            break

    all_legit = top_urls + mid_urls
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for u in all_legit:
            f.write(u + "\n")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(tier_map, f, indent=2)

    print(
        f"Saved {len(all_legit)} legitimate URLs ({len(top_urls)} top-1000 + "
        f"{len(mid_urls)} rank 5000-6000) to {output_path}"
    )
    return all_legit


if __name__ == "__main__":
    collect_phishing_urls()
    collect_legitimate_urls()
