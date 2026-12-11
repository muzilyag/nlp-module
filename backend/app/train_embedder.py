from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.metrics import silhouette_score

from app.nlp.io_parsers import parse_clusters_file
from app.nlp.text_ops import strip_stopwords_for_embedding

BASE_MODEL = "cointegrated/rubert-tiny2"


def _collect_cluster_files(raw_dir: Path) -> list[Path]:
    target_dir = raw_dir / "embedder" if (raw_dir / "embedder").is_dir() else raw_dir
    return sorted(
        f for f in target_dir.glob("*")
        if f.is_file() and f.suffix.lower() in {".xlsx", ".xls", ".csv"}
    )


def _split_by_cluster(df: pd.DataFrame, val_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    clusters = df["cluster"].unique().tolist()
    rng.shuffle(clusters)
    n_val = max(2, int(len(clusters) * val_ratio))
    val_set = set(clusters[:n_val])
    val_df = df[df["cluster"].isin(val_set)].reset_index(drop=True)
    train_df = df[~df["cluster"].isin(val_set)].reset_index(drop=True)
    return train_df, val_df


def _sample_triplets(df: pd.DataFrame, pairs_per_anchor: int, seed: int) -> list[tuple[str, str, str]]:
    rng = np.random.default_rng(seed)
    triplets: list[tuple[str, str, str]] = []
    all_phrases = df["embed_text"].tolist()

    for _, dom_df in df.groupby("domain"):
        cl_map = {
            str(cl): grp["embed_text"].tolist()
            for cl, grp in dom_df.groupby("cluster")
            if len(grp) >= 2
        }
        cl_names = list(cl_map.keys())
        for cl_name, phrases in cl_map.items():
            siblings = [p for c in cl_names if c != cl_name for p in cl_map[c]]
            neg_pool = siblings if siblings else all_phrases
            for i, anchor in enumerate(phrases):
                pos_pool = [p for j, p in enumerate(phrases) if j != i]
                k = min(pairs_per_anchor, len(pos_pool))
                chosen_pos = rng.choice(pos_pool, size=k, replace=False)
                chosen_neg = rng.choice(neg_pool, size=k, replace=len(neg_pool) < k)
                for pos, neg in zip(chosen_pos, chosen_neg):
                    triplets.append((str(anchor), str(pos), str(neg)))
    return triplets


def _evaluate(
    model: SentenceTransformer,
    val_df: pd.DataFrame,
    val_triplets: list[tuple[str, str, str]],
) -> dict[str, float]:
    model.eval()
    texts = val_df["embed_text"].tolist()
    labels = pd.factorize(val_df["cluster"])[0]
    embs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sil = float(silhouette_score(embs, labels, metric="cosine")) if len(set(labels)) >= 2 else 0.0

    if not val_triplets:
        return {"val_silhouette": round(sil, 4), "val_triplet_accuracy": 0.0, "val_cosine_margin": 0.0}

    anchors = [t[0] for t in val_triplets]
    positives = [t[1] for t in val_triplets]
    negatives = [t[2] for t in val_triplets]
    a_emb = model.encode(anchors, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    p_emb = model.encode(positives, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    n_emb = model.encode(negatives, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    pos_sim = np.sum(a_emb * p_emb, axis=1)
    neg_sim = np.sum(a_emb * n_emb, axis=1)
    acc = float(np.mean(pos_sim > neg_sim))
    margin = float(np.mean(pos_sim - neg_sim))
    return {
        "val_silhouette": round(sil, 4),
        "val_triplet_accuracy": round(acc, 4),
        "val_cosine_margin": round(margin, 4),
    }


def train(
    raw_dir: Path,
    out_dir: Path,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 3e-5,
    scale: float = 20.0,
    seed: int = 42,
) -> dict[str, Any]:
    files = _collect_cluster_files(raw_dir)
    if not files:
        raise FileNotFoundError(
            f"Файлы кластеров (.xlsx/.xls/.csv) не найдены в {raw_dir}"
        )

    print(f"Найдены файлы для эмбеддера ({len(files)}): {[f.name for f in files]}", flush=True)
    df = pd.concat([parse_clusters_file(f) for f in files], ignore_index=True)
    df["embed_text"] = df["phrase"].map(strip_stopwords_for_embedding)
    df = df[df["embed_text"] != ""].reset_index(drop=True)

    train_df, val_df = _split_by_cluster(df, val_ratio=0.2, seed=seed)
    train_triplets = _sample_triplets(train_df, pairs_per_anchor=2, seed=seed)
    val_triplets = _sample_triplets(val_df, pairs_per_anchor=1, seed=seed + 1)

    torch.manual_seed(seed)
    model = SentenceTransformer(BASE_MODEL, device="cpu")
    model.max_seq_length = 64

    before_metrics = _evaluate(model, val_df, val_triplets)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    epoch_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_triplets))
        losses: list[float] = []

        for start in range(0, len(order), batch_size):
            batch_idx = order[start:start + batch_size]
            anchors = [train_triplets[i][0] for i in batch_idx]
            positives = [train_triplets[i][1] for i in batch_idx]
            negatives = [train_triplets[i][2] for i in batch_idx]

            a_vec = F.normalize(model(model.tokenize(anchors))["sentence_embedding"], p=2, dim=1)
            p_vec = F.normalize(model(model.tokenize(positives))["sentence_embedding"], p=2, dim=1)
            n_vec = F.normalize(model(model.tokenize(negatives))["sentence_embedding"], p=2, dim=1)

            candidates = torch.cat([p_vec, n_vec], dim=0)
            logits = torch.matmul(a_vec, candidates.T) * scale
            targets = torch.arange(len(anchors), dtype=torch.long)
            loss = F.cross_entropy(logits, targets)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        mean_loss = round(float(np.mean(losses)), 4)
        epoch_losses.append(mean_loss)
        print(f"Epoch {epoch}/{epochs} | loss={mean_loss}", flush=True)

    elapsed_sec = round(time.perf_counter() - t0, 1)
    after_metrics = _evaluate(model, val_df, val_triplets)

    model_dir = out_dir / "rubert-tiny2-finetuned"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_dir))

    report = {
        "base_model": BASE_MODEL,
        "saved_model_dir": str(model_dir),
        "source_files": [f.name for f in files],
        "total_phrases": int(len(df)),
        "total_clusters": int(df["cluster"].nunique()),
        "train_triplets": len(train_triplets),
        "val_triplets": len(val_triplets),
        "epochs": epochs,
        "epoch_losses": epoch_losses,
        "elapsed_seconds": elapsed_sec,
        "metrics_before": before_metrics,
        "metrics_after": after_metrics,
    }
    report_path = out_dir / "training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("/app/raw_data/embedder"))
    parser.add_argument("--out-dir", type=Path, default=Path("/app/models_artifacts"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()
    train(args.raw_dir, args.out_dir, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()