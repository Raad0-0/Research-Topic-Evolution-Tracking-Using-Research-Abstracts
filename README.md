# Research Topic Evolution Tracking Using Research Abstracts

Improving temporal cluster matching for research topic evolution tracking, using research abstracts.

Fixed scope (see `scope.md`): Federated Learning, OpenAlex Works API, 2018–2025, English journal articles and conference papers with reconstructable abstracts.

## Method

- Cluster each year's abstracts with `sklearn.cluster.KMeans` on `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Baseline matcher: centroid cosine similarity between year-to-year clusters.
- Proposed matcher: a hybrid transition score combining embedding similarity, keyword overlap, and size continuity.
- This project improves temporal cluster matching only. It does not build a full dynamic topic model.

## Structure

```
.
├── scope.md            # Scope lock: field, data source, time range, methods
├── src/
│   ├── collect_openalex_raw_data.py
│   ├── collected_raw_data_to_csv.py
│   ├── embeddings.py
│   ├── extract_keywords.py
│   ├── match_baseline.py
│   └── yearly_splits.py
└── notebooks/
    ├── centroids.ipynb
    ├── collect_openalex.ipynb
    ├── match_hybrid.ipynb
    ├── yearly_cluster.ipynb
    └── yearly_dplits.ipynb
```

## Setup

No requirements file is committed yet. The dependencies named in `scope.md` are `sentence-transformers` (for `all-MiniLM-L6-v2`) and `scikit-learn` (for KMeans). Install them in a virtual environment, then run the scripts in `src/` and explore the analysis in `notebooks/`.

```bash
pip install sentence-transformers scikit-learn
```

## Repository

https://github.com/Raad0-0/Research-Topic-Evolution-Tracking-Using-Research-Abstracts
