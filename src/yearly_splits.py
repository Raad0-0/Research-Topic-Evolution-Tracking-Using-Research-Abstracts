import pandas as pd
from pathlib import Path

# =========================
# PATHS
# =========================a
PROCESSED_DIR = Path("../data/processed")
INPUT_CSV = PROCESSED_DIR / "openalex_federated_learning_final_dataset.csv"

YEAR_SPLITS_DIR = PROCESSED_DIR / "year_splits"
YEAR_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = PROCESSED_DIR / "openalex_federated_learning_yearly_split_summary.csv"

# =========================
# LOAD
# =========================
df = pd.read_csv(INPUT_CSV)

# =========================
# CHECK REQUIRED COLUMNS
# =========================
required_cols = [
    "paper_id",
    "title",
    "abstract",
    "publication_year",
    "search_query_used"
]

missing = [col for col in required_cols if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# =========================
# CLEAN FOR DAY 6
# =========================
df = df[
    df["paper_id"].notna() &
    df["title"].notna() &
    df["abstract"].notna() &
    df["publication_year"].notna()
].copy()

df["publication_year"] = df["publication_year"].astype(int)
df["abstract_word_count"] = df["abstract"].astype(str).str.split().str.len()

# Keep only target years for this project
df = df[df["publication_year"].between(2020, 2025)].copy()

# =========================
# SAVE YEAR SPLITS
# =========================
summary_rows = []

for year, group in df.groupby("publication_year"):
    group = group.sort_values(["title"], na_position="last").reset_index(drop=True)

    out_file = YEAR_SPLITS_DIR / f"year_{year}.csv"
    group.to_csv(out_file, index=False)

    summary_rows.append({
        "publication_year": year,
        "paper_count": len(group),
        "avg_abstract_words": round(group["abstract_word_count"].mean(), 1),
        "unique_search_terms": group["search_query_used"].nunique(),
        "file_name": out_file.name
    })

# =========================
# SAVE SUMMARY
# =========================
summary_df = pd.DataFrame(summary_rows).sort_values("publication_year")
summary_df.to_csv(SUMMARY_CSV, index=False)

# =========================
# PRINT REPORT
# =========================
print("\n===== DAY 6 COMPLETE =====")
print(summary_df.to_string(index=False))
print(f"\nSaved yearly files to: {YEAR_SPLITS_DIR}")
print(f"Saved summary to: {SUMMARY_CSV}")