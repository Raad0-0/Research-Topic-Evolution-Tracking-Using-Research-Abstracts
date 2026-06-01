import requests
import time
import json
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# =========================
# CONFIG
# =========================
BASE_URL = "https://api.openalex.org/works"

SEARCH_TERMS = [
    "federated learning",
    "federated averaging",
    "federated optimization",
    "personalized federated learning",
    "non-iid federated learning",
    "client drift federated learning",
]

START_YEAR = 2020
END_YEAR = 2025

PER_PAGE = 100
SLEEP_SECONDS = 1.5
MAX_ATTEMPTS = 6

OUT_DIR = Path("../data")
RAW_DIR = OUT_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

headers = {
    "User-Agent": "Raad-Project/1.0 (mailto:raadalahnaf@gmail.com)"
}

# =========================
# SESSION + RETRY
# =========================
session = requests.Session()

retry_strategy = Retry(
    total=5,
    connect=5,
    read=5,
    status=5,
    backoff_factor=1,
    status_forcelist=[500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True,
)
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("https://", adapter)
session.mount("http://", adapter)

# =========================
# HELPERS
# =========================
def make_request(params, attempt_limit=MAX_ATTEMPTS):
    for attempt in range(1, attempt_limit + 1):
        try:
            response = session.get(
                BASE_URL,
                params=params,
                headers=headers,
                timeout=(15, 60)
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "unknown")
                remaining = response.headers.get("X-RateLimit-Remaining", "unknown")
                reset = response.headers.get("X-RateLimit-Reset", "unknown")

                print("\n[STOP] OpenAlex rate limit hit (429).")
                print(f"Retry-After: {retry_after} seconds")
                print(f"X-RateLimit-Remaining: {remaining}")
                print(f"X-RateLimit-Reset: {reset} seconds")
                print("Stopping collection now. Resume after the quota resets.")
                raise SystemExit(1)

            response.raise_for_status()
            return response.json()

        except requests.exceptions.HTTPError as e:
            wait_time = min(2 ** attempt, 60)
            print(f"HTTP error (attempt {attempt}/{attempt_limit}): {e}")

            if attempt == attempt_limit:
                raise

            print(f"Sleeping {wait_time}s before retry...")
            time.sleep(wait_time)

        except requests.exceptions.RequestException as e:
            wait_time = min(2 ** attempt, 60)
            print(f"Request failed (attempt {attempt}/{attempt_limit}): {e}")

            if attempt == attempt_limit:
                raise

            print(f"Sleeping {wait_time}s before retry...")
            time.sleep(wait_time)
            
def fetch_year_term_to_file(year, search_term, raw_path, max_records=None):
    cursor = "*"
    page_count = 0
    collected_count = 0
    all_works_for_this_file = []

    while True:
        params = {
            "search": search_term,
            "filter": f"publication_year:{year}",
            "per-page": PER_PAGE,
            "cursor": cursor
        }

        result = make_request(params)
        works = result.get("results", [])

        if not works:
            break

        for work in works:
            if isinstance(work, dict):
                work["_matched_search_term"] = search_term
                work["_matched_year"] = year

        all_works_for_this_file.extend(works)
        page_count += 1
        collected_count += len(works)

        if page_count % 5 == 0:
            print(f"  {search_term} | {year} | pages: {page_count} | collected: {collected_count}")

        cursor = result.get("meta", {}).get("next_cursor")
        if not cursor:
            break

        if max_records and collected_count >= max_records:
            all_works_for_this_file = all_works_for_this_file[:max_records]
            break

        time.sleep(SLEEP_SECONDS)

    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(all_works_for_this_file, f, ensure_ascii=False, indent=2)

    print(f"Saved file: {raw_path.name} | records: {len(all_works_for_this_file)}")

# =========================
# COLLECTION ONLY
# =========================
for search_term in SEARCH_TERMS:
    for year in range(START_YEAR, END_YEAR + 1):
        safe_term = search_term.lower().replace(" ", "_").replace("-", "_")
        raw_path = RAW_DIR / f"openalex_raw_{safe_term}_{year}.json"

        if raw_path.exists():
            print(f"Skipping existing file: {raw_path.name}")
            continue

        print(f"\nCollecting: {search_term} | {year}")
        fetch_year_term_to_file(year, search_term, raw_path)

print("\nRaw download phase complete.")