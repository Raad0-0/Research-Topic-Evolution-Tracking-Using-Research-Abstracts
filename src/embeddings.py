import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# =========================
# PATHS
# =========================
PROCESSED_DIR = Path("../data/processed")
INPUT_CSV = PROCESSED_DIR / "openalex_federated_learning_final_dataset.csv"
EMBED_DIR = PROCESSED_DIR / "embeddings"
EMBED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_NPZ = EMBED_DIR / "federated_learning_embeddings.npz"
OUTPUT_MAP = EMBED_DIR / "federated_learning_embeddings_map.csv"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(INPUT_CSV)

required_cols = ["paper_id", "title", "abstract", "publication_year"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df[df["abstract"].notna()].copy()
df["text_for_embedding"] = (df["title"].fillna("") + ". " + df["abstract"].fillna("")).str.strip()

# =========================
# MODEL
# =========================
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# =========================
# EMBEDDINGS
# =========================
texts = df["text_for_embedding"].tolist()
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = np.asarray(embeddings, dtype=np.float32)

# =========================
# SAVE
# =========================
np.savez_compressed(
    OUTPUT_NPZ,
    embeddings=embeddings,
    paper_id=df["paper_id"].values,
    publication_year=df["publication_year"].values
)

df[["paper_id", "title", "publication_year"]].to_csv(OUTPUT_MAP, index=False)

print("Day 8 complete.")
print(f"Saved embeddings: {OUTPUT_NPZ}")
print(f"Saved mapping:    {OUTPUT_MAP}")
print(f"Shape: {embeddings.shape}")