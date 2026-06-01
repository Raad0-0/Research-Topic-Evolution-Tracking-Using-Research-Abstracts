import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# PATHS
# =========================
PROCESSED_DIR = Path("../data/processed")
EMBED_DIR = PROCESSED_DIR / "embeddings"
CLUSTER_DIR = Path("../data/clusters")
OUT_DIR = CLUSTER_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_NPZ = EMBED_DIR / "federated_learning_embeddings.npz"
ASSIGN_PATH = CLUSTER_DIR / "yearly_cluster_assignments.csv"
KW_PATH = CLUSTER_DIR / "yearly_cluster_keywords.csv"

CENTROID_PATH = OUT_DIR / "cluster_centroids.csv"
BASELINE_PATH = OUT_DIR / "baseline_cluster_matches.csv"

# =========================
# LOAD DATA
# =========================
data = np.load(EMBED_NPZ, allow_pickle=True)
embeddings = data["embeddings"]
paper_ids = data["paper_id"].astype(str)
years = data["publication_year"].astype(int)

assign = pd.read_csv(ASSIGN_PATH)
assign["paper_id"] = assign["paper_id"].astype(str)
assign["publication_year"] = assign["publication_year"].astype(int)
assign["cluster_id"] = assign["cluster_id"].astype(int)

kw_df = pd.read_csv(KW_PATH) if KW_PATH.exists() else pd.DataFrame()

embed_df = pd.DataFrame({
    "paper_id": paper_ids,
    "publication_year": years
})

# add row index in embedding array
embed_df["row_idx"] = np.arange(len(embed_df))

merged = assign.merge(embed_df, on=["paper_id", "publication_year"], how="left")
merged = merged.dropna(subset=["row_idx"]).copy()
merged["row_idx"] = merged["row_idx"].astype(int)

# =========================
# CENTROIDS
# =========================
centroid_rows = []
for (year, cid), grp in merged.groupby(["publication_year", "cluster_id"]):
    idxs = grp["row_idx"].values
    vecs = embeddings[idxs]
    centroid = vecs.mean(axis=0)
    centroid_rows.append({
        "publication_year": year,
        "cluster_id": cid,
        "cluster_size": len(grp),
        "centroid_vector": centroid
    })

centroid_df = pd.DataFrame(centroid_rows)

# save centroid vectors separately as object in npz
centroid_matrix = np.vstack(centroid_df["centroid_vector"].values)
centroid_meta = centroid_df[["publication_year", "cluster_id", "cluster_size"]].copy()

np.savez_compressed(
    OUT_DIR / "cluster_centroids.npz",
    centroids=centroid_matrix,
    publication_year=centroid_meta["publication_year"].values,
    cluster_id=centroid_meta["cluster_id"].values,
    cluster_size=centroid_meta["cluster_size"].values
)

centroid_meta.to_csv(CENTROID_PATH, index=False)

# =========================
# BASELINE MATCHES
# =========================
match_rows = []
years_sorted = sorted(centroid_meta["publication_year"].unique())

for y1, y2 in zip(years_sorted[:-1], years_sorted[1:]):
    c1 = centroid_meta[centroid_meta["publication_year"] == y1].reset_index(drop=True)
    c2 = centroid_meta[centroid_meta["publication_year"] == y2].reset_index(drop=True)

    if c1.empty or c2.empty:
        continue

    m1 = centroid_df[centroid_df["publication_year"] == y1].reset_index(drop=True)
    m2 = centroid_df[centroid_df["publication_year"] == y2].reset_index(drop=True)

    mat = cosine_similarity(np.vstack(m1["centroid_vector"].values),
                            np.vstack(m2["centroid_vector"].values))

    for i, row in m1.iterrows():
        best_j = int(np.argmax(mat[i]))
        best_score = float(mat[i, best_j])

        match_rows.append({
            "year_from": y1,
            "cluster_from": int(row["cluster_id"]),
            "size_from": int(row["cluster_size"]),
            "year_to": y2,
            "cluster_to": int(m2.loc[best_j, "cluster_id"]),
            "size_to": int(m2.loc[best_j, "cluster_size"]),
            "cosine_similarity": best_score
        })

baseline = pd.DataFrame(match_rows).sort_values(["year_from", "cluster_from"])
baseline.to_csv(BASELINE_PATH, index=False)

print("Centroid computation complete.")
print(f"Saved centroids: {CENTROID_PATH}")
print(f"Saved baseline matches: {BASELINE_PATH}")
print(baseline.head(15).to_string(index=False))