import json
import pandas as pd
from pathlib import Path

# =========================
# PATHS
# =========================
RAW_DIR = Path("../data/raw")
PROCESSED_DIR = Path("../data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MIN_ABSTRACT_WORDS = 20   # drop abstracts that are too short to be useful
VALID_YEARS = set(range(2018, 2026))

# =========================
# HELPERS
# =========================
def safe_get(d, *keys, default=None):
    current = d
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def reconstruct_abstract(inv):
    if not isinstance(inv, dict) or not inv:
        return None
    pos = {}
    for word, idxs in inv.items():
        if not isinstance(idxs, list):
            continue
        for i in idxs:
            if isinstance(i, int):
                pos[i] = word
    if not pos:
        return None
    return " ".join(pos[k] for k in sorted(pos))


def safe_authors(work):
    auths = work.get("authorships")
    if not isinstance(auths, list):
        return None
    names = [
        safe_get(a, "author", "display_name")
        for a in auths if isinstance(a, dict)
    ]
    names = [n for n in names if n]
    return ", ".join(names) if names else None


def safe_author_ids(work):
    auths = work.get("authorships")
    if not isinstance(auths, list):
        return None
    ids = [
        safe_get(a, "author", "id")
        for a in auths if isinstance(a, dict)
    ]
    ids = [i for i in ids if i]
    return "; ".join(ids) if ids else None


def parse_work(work):
    if not isinstance(work, dict):
        return None
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    if not abstract:
        return None
    abstract = " ".join(abstract.split())   # normalize whitespace
    word_count = len(abstract.split())
    if word_count < MIN_ABSTRACT_WORDS:
        return None
    return {
        "paper_id":           work.get("id"),
        "doi":                work.get("doi"),
        "title":              work.get("title") or work.get("display_name"),
        "abstract":           abstract,
        "abstract_word_count": word_count,
        "publication_year":   work.get("publication_year"),
        "type":               work.get("type"),
        "cited_by_count":     work.get("cited_by_count"),
        "is_open_access":     safe_get(work, "open_access", "is_oa"),
        "source":             safe_get(work, "primary_location", "source", "display_name"),
        "source_type":        safe_get(work, "primary_location", "source", "type"),
        "landing_page_url":   safe_get(work, "primary_location", "landing_page_url"),
        "authors":            safe_authors(work),
        "author_ids":         safe_author_ids(work),   # added for reproducibility
        "search_query_used":  work.get("_matched_search_term"),
        "download_timestamp": work.get("updated_date") or work.get("created_date"),
    }

# =========================
# LOAD + PARSE RAW FILES
# =========================
json_files = sorted(RAW_DIR.glob("openalex_raw_*.json"))
if not json_files:
    raise FileNotFoundError(f"No raw JSON files found in {RAW_DIR}")

rows = []
for fp in json_files:
    print(f"Reading: {fp.name}")
    try:
        works = json.loads(fp.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  ERROR reading {fp.name}: {e}")
        continue
    if not isinstance(works, list):
        print(f"  Skipped (unexpected structure): {fp.name}")
        continue
    parsed = [parse_work(w) for w in works]
    parsed = [p for p in parsed if p is not None]
    rows.extend(parsed)
    print(f"  Valid rows: {len(parsed)} / {len(works)}")

print(f"\nTotal rows before cleaning: {len(rows)}")

# =========================
# BUILD + CLEAN DATAFRAME
# =========================
df = pd.DataFrame(rows)

before = len(df)

# keep only rows with title, year, abstract
df = df[
    df["title"].notna() &
    df["publication_year"].notna() &
    df["abstract"].notna()
].copy()

# keep only years in valid range
df = df[df["publication_year"].isin(VALID_YEARS)].copy()

after_filter = len(df)

# deduplicate by paper_id
df = df.drop_duplicates(subset=["paper_id"]).reset_index(drop=True)
after_dedup = len(df)

# sort
df = df.sort_values(["publication_year", "title"], na_position="last").reset_index(drop=True)

# =========================
# SAVE
# =========================
dataset_path     = PROCESSED_DIR / "openalex_federated_learning_final_dataset.csv"
year_summary_path = PROCESSED_DIR / "openalex_federated_learning_year_summary.csv"
type_summary_path = PROCESSED_DIR / "openalex_federated_learning_type_summary.csv"

df.to_csv(dataset_path, index=False)

year_summary = (
    df.groupby("publication_year")
    .agg(paper_count=("paper_id", "count"),
         avg_abstract_words=("abstract_word_count", "mean"))
    .round(1)
    .reset_index()
)
year_summary.to_csv(year_summary_path, index=False)

type_summary = (
    df.groupby("type")
    .size()
    .reset_index(name="paper_count")
    .sort_values("paper_count", ascending=False)
)
type_summary.to_csv(type_summary_path, index=False)

# =========================
# REPORT
# =========================
print("\n===== CLEANING REPORT =====")
print(f"Raw rows parsed:          {before}")
print(f"After year/title/abstract filter: {after_filter}")
print(f"After dedup:              {after_dedup}")
print(f"Duplicates removed:       {after_filter - after_dedup}")
print(f"\nSaved dataset:      {dataset_path}")
print(f"Saved year summary: {year_summary_path}")
print(f"Saved type summary: {type_summary_path}")

print("\nYear summary:")
print(year_summary.to_string(index=False))

print("\nType summary (top 10):")
print(type_summary.head(10).to_string(index=False))

print("\nSample rows (3):")
print(df[["paper_id", "title", "publication_year", "abstract_word_count", "cited_by_count"]].head(3).to_string(index=False))