"""
Top up `data/phishing` to >= 450 live, deduplicated phishing webpages using
PhishUnt (`phishunt.io/feed.txt`), CERT.PL (`hole.cert.pl`), and Phishing Army.
"""

import os
import requests
import urllib3

from topup_dataset import HEADERS, download_batch


def fetch_phishunt(seen):
    urls = []
    try:
        r = requests.get("https://phishunt.io/feed.txt", headers=HEADERS, timeout=20)
        if r.status_code == 200:
            for line in r.text.splitlines():
                u = line.strip()
                if u.startswith("http") and u not in seen:
                    seen.add(u)
                    urls.append(u)
        print(f"[PhishUnt] +{len(urls)} new URLs")
    except Exception as e:
        print(f"[PhishUnt] Error: {e}")
    return urls


def fetch_certpl_tail(seen, limit=2500):
    urls = []
    try:
        r = requests.get("https://hole.cert.pl/domains/v2/domains.txt", headers=HEADERS, timeout=30)
        if r.status_code == 200:
            lines = [ln.strip() for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            # Take newest entries from the tail in reverse order
            for dom in reversed(lines):
                if "." not in dom:
                    continue
                u = f"https://{dom}"
                if u not in seen:
                    seen.add(u)
                    urls.append(u)
                    if len(urls) >= limit:
                        break
        print(f"[CERT.PL] +{len(urls)} new domain URLs")
    except Exception as e:
        print(f"[CERT.PL] Error: {e}")
    return urls


def fetch_phishing_army(seen, limit=2500):
    urls = []
    try:
        r = requests.get("https://phishing.army/download/phishing_army_blocklist.txt", headers=HEADERS, timeout=30)
        if r.status_code == 200:
            lines = [ln.strip() for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            for dom in reversed(lines):
                if "." not in dom:
                    continue
                u = f"https://{dom}"
                if u not in seen:
                    seen.add(u)
                    urls.append(u)
                    if len(urls) >= limit:
                        break
        print(f"[PhishingArmy] +{len(urls)} new domain URLs")
    except Exception as e:
        print(f"[PhishingArmy] Error: {e}")
    return urls


def main():
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    existing = [u.strip() for u in open("data/phishing_urls.txt", encoding="utf-8") if u.strip()]
    seen = set(existing)

    candidates = []
    candidates.extend(fetch_phishunt(seen))

    kept = len([d for d in os.listdir("data/phishing") if os.path.isdir(os.path.join("data/phishing", d))])
    if kept < 450 and candidates:
        with open("data/phishing_urls.txt", "a", encoding="utf-8") as f:
            for u in candidates:
                f.write(u + "\n")
        kept = download_batch(candidates, "data/phishing", target_kept=450, batch_size=300, max_workers=32)

    if kept < 450:
        more = fetch_certpl_tail(seen, limit=2500)
        if more:
            with open("data/phishing_urls.txt", "a", encoding="utf-8") as f:
                for u in more:
                    f.write(u + "\n")
            kept = download_batch(more, "data/phishing", target_kept=450, batch_size=400, max_workers=32)

    if kept < 450:
        more2 = fetch_phishing_army(seen, limit=2500)
        if more2:
            with open("data/phishing_urls.txt", "a", encoding="utf-8") as f:
                for u in more2:
                    f.write(u + "\n")
            kept = download_batch(more2, "data/phishing", target_kept=450, batch_size=400, max_workers=32)

    print(f"Final phishing dataset count: {kept}")


if __name__ == "__main__":
    main()
