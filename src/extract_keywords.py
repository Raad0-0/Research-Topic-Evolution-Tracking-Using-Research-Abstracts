from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

PROCESSED_DIR = Path("../data/processed")
CLUSTER_DIR = Path("../data/clusters")

ASSIGN_PATH = CLUSTER_DIR / "yearly_cluster_assignments.csv"
MASTER_PATH = PROCESSED_DIR / "openalex_federated_learning_final_dataset.csv"
OUT_PATH = CLUSTER_DIR / "yearly_cluster_keywords.csv"

assignments = pd.read_csv(ASSIGN_PATH)
master = pd.read_csv(MASTER_PATH)

assignments["paper_id"] = assignments["paper_id"].astype(str)
master["paper_id"] = master["paper_id"].astype(str)

merged = assignments.merge(
    master[["paper_id", "title", "abstract", "publication_year"]],
    on=["paper_id", "publication_year"],
    how="left"
)

merged["text"] = (merged["title"].fillna("") + ". " + merged["abstract"].fillna("")).str.strip()

rows = []
for (year, cluster_id), grp in merged.groupby(["publication_year", "cluster_id"]):
    docs = grp["text"].dropna().tolist()
    if not docs:
        continue

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
    X = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    scores = np.asarray(X.mean(axis=0)).ravel()
    top_idx = scores.argsort()[::-1][:10]

    rows.append({
        "publication_year": year,
        "cluster_id": cluster_id,
        "cluster_size": len(grp),
        "top_keywords": ", ".join(terms[top_idx]),
        "sample_titles": " | ".join(grp["title"].dropna().astype(str).head(3).tolist())
    })

kw = pd.DataFrame(rows).sort_values(["publication_year", "cluster_id"])
kw.to_csv(OUT_PATH, index=False)

print("Day 10 complete.")
print(kw.head(15).to_string(index=False))
print(f"\nSaved: {OUT_PATH}")