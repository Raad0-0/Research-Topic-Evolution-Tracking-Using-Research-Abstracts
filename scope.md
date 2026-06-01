# Scope Lock

## Project title
Improving Temporal Cluster Matching for Research Topic Evolution Tracking Using Research Abstracts

## Fixed research field
Federated Learning

## Fixed data source
OpenAlex Works API

## Fixed time range
2018–2025

## Inclusion rules
- Works with abstracts available
- English where possible
- Journal articles and conference papers if practical
- Search focused on Federated Learning terms

## Exclusion rules
- Records without reconstructable abstracts
- Duplicates
- Non-English records if language filtering is feasible
- Years with too few papers for stable clustering

## Fixed baseline
Centroid cosine similarity for year-to-year cluster matching

## Fixed proposed method
Hybrid transition score combining:
- embedding similarity
- keyword overlap
- size continuity

## Fixed project boundary
This project improves temporal cluster matching only.
It does not build a full dynamic topic model.

Research field: Federated Learning.

Data source: OpenAlex Works API.

Time range: 2018–2025.

Abstract requirement: only works with abstracts.

Language: English where possible.

Document types: journal articles and conference papers if filterable.

Embedding model: sentence-transformers/all-MiniLM-L6-v2.

Clustering method: sklearn.cluster.KMeans.

Baseline matcher: centroid cosine similarity.

Proposed matcher: hybrid score using embedding similarity, keyword overlap, and size continuity.