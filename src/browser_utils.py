"""
Phase 4 (Step 4.1): Browser automation helper using headless Google Chrome.
"""

import glob
import os

# Configure environment before importing webdriver_manager
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"
os.environ.setdefault("WDM_LOCAL", "1")

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager


def _find_cached_chromedriver():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    patterns = [
        os.path.join(project_root, ".wdm", "**", "chromedriver"),
        os.path.expanduser("~/.wdm/**/chromedriver"),
    ]
    for pattern in patterns:
        for path in sorted(glob.glob(pattern, recursive=True), reverse=True):
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
    return None


def get_driver(page_load_timeout=15):
    """Initialize and return a headless Chrome WebDriver instance."""
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--window-size=1366,768")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--disable-extensions")
    options.page_load_strategy = "eager"

    cached = _find_cached_chromedriver()
    if cached:
        service = Service(cached)
        driver = webdriver.Chrome(service=service, options=options)
    else:
        try:
            service = Service(ChromeDriverManager().install())
            driver = webdriver.Chrome(service=service, options=options)
        except Exception:
            driver = webdriver.Chrome(options=options)

    driver.set_page_load_timeout(page_load_timeout)
    return driver
