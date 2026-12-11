from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return arr / norms


def deduplicate_semantic_clones(embeddings: np.ndarray, threshold: float = 0.96) -> np.ndarray:
    n = embeddings.shape[0]
    if n <= 1:
        return np.ones(n, dtype=bool)
    normed = l2_normalize(embeddings)
    sim = normed @ normed.T
    keep = np.ones(n, dtype=bool)
    for i in range(n - 1):
        if not keep[i]:
            continue
        dup_idx = np.where(sim[i, i + 1:] >= threshold)[0] + (i + 1)
        keep[dup_idx] = False
    return keep


def run_agglomerative(embeddings: np.ndarray, threshold: float) -> np.ndarray:
    n = embeddings.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([1], dtype=int)
    dist_thr = max(0.01, min(1.99, 1.0 - float(threshold)))
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=dist_thr,
    )
    raw_labels = model.fit_predict(embeddings)
    counts: dict[int, int] = defaultdict(int)
    for lbl in raw_labels:
        counts[int(lbl)] += 1
    ordered = sorted(counts.keys(), key=lambda x: (-counts[x], x))
    remap = {old: idx + 1 for idx, old in enumerate(ordered)}
    return np.array([remap[int(lbl)] for lbl in raw_labels], dtype=int)


def compute_cluster_metrics(embeddings: np.ndarray, labels: np.ndarray) -> dict[str, Optional[float]]:
    n_samples = len(labels)
    n_clusters = len(set(labels.tolist()))
    if n_clusters < 2 or n_clusters >= n_samples:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    return {
        "silhouette": round(float(silhouette_score(embeddings, labels, metric="cosine")), 4),
        "davies_bouldin": round(float(davies_bouldin_score(embeddings, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(embeddings, labels)), 2),
    }


def sweep_thresholds(
    embeddings: np.ndarray,
    default_threshold: float,
    start: float = 0.50,
    steps: int = 9,
    step: float = 0.05,
) -> tuple[list[dict[str, Any]], float, dict[float, np.ndarray]]:
    n_samples = embeddings.shape[0]
    sweep: list[dict[str, Any]] = []
    labels_by_thr: dict[float, np.ndarray] = {}
    best_thr = default_threshold
    best_sil = -2.0
    max_meaningful = max(2, int(n_samples * 0.55))

    for idx in range(steps):
        thr = round(start + step * idx, 2)
        labels = run_agglomerative(embeddings, thr)
        labels_by_thr[thr] = labels
        n_cl = len(set(labels.tolist()))
        metrics = compute_cluster_metrics(embeddings, labels)
        sweep.append({"threshold": thr, "n_clusters": n_cl, **metrics})
        sil = metrics["silhouette"]
        if sil is not None and 2 <= n_cl <= max_meaningful and sil > best_sil:
            best_sil = sil
            best_thr = thr

    return sweep, best_thr, labels_by_thr