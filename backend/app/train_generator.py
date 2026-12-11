from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import settings
from app.nlp.io_parsers import parse_ads_file
from app.nlp.neural_ad_gen import format_prompt, parse_generated_ad
from app.nlp.text_ops import lemmatize_phrase

BASE_GEN_MODEL = "ai-forever/rugpt3small_based_on_gpt2"


def _find_ads_files(raw_dir: Path) -> list[Path]:
    target_dir = raw_dir / "generator" if (raw_dir / "generator").is_dir() else raw_dir
    return sorted(
        f for f in target_dir.glob("*")
        if f.is_file() and f.suffix.lower() in {".xlsx", ".xls", ".csv"}
    )


def _build_encoded_examples(
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int = 96,
) -> list[tuple[list[int], list[int]]]:
    examples: list[tuple[list[int], list[int]]] = []
    eos_id = tokenizer.eos_token_id
    for row in df.itertuples(index=False):
        prompt = format_prompt(str(row.context_phrase))
        completion = f" {row.title}\nТекст: {row.body_text}"
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        c_ids = tokenizer.encode(completion, add_special_tokens=False) + [eos_id]

        ids = (p_ids + c_ids)[:max_length]
        prompt_cut = min(len(p_ids), len(ids))
        labels = ([-100] * prompt_cut) + ids[prompt_cut:]
        if any(lbl != -100 for lbl in labels):
            examples.append((ids, labels))
    return examples


def _collate_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x[0]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for ids, lbls in batch:
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attn_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(lbls + [-100] * pad_n)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn_mask, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def _eval_perplexity(
    model: Any,
    val_examples: list[tuple[list[int], list[int]]],
    pad_id: int,
    batch_size: int = 8,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for start in range(0, len(val_examples), batch_size):
            batch = val_examples[start:start + batch_size]
            inp, mask, lbls = _collate_batch(batch, pad_id)
            out = model(input_ids=inp, attention_mask=mask, labels=lbls)
            losses.append(float(out.loss.item()))
    mean_loss = float(np.mean(losses)) if losses else 10.0
    return round(float(math.exp(min(mean_loss, 12.0))), 2)


def _eval_generation_quality(
    model: Any,
    tokenizer: Any,
    embedder: SentenceTransformer,
    val_df: pd.DataFrame,
    eval_samples: int = 16,
    num_candidates: int = 3,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    subset = val_df.head(eval_samples)
    cosines: list[float] = []
    clean_fits: list[float] = []
    samples_out: list[dict[str, Any]] = []

    with torch.no_grad():
        for row in subset.itertuples(index=False):
            query = str(row.context_phrase)
            prompt = format_prompt(query)
            enc = tokenizer(prompt, return_tensors="pt")
            plen = enc["input_ids"].shape[1]
            outs = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=60,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                temperature=0.72,
                repetition_penalty=1.18,
                num_return_sequences=num_candidates,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            cands = []
            for seq in outs:
                cont = tokenizer.decode(seq[plen:], skip_special_tokens=False)
                t, b, fit = parse_generated_ad(cont, query)
                if t and b:
                    cands.append((t, b, fit))
            if not cands:
                continue

            n_c = len(cands)
            all_vecs = embedder.encode(
                [query] + [c[0] for c in cands] + [c[1] for c in cands],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            q_vec = all_vecs[0]
            t_vecs = all_vecs[1:1 + n_c]
            b_vecs = all_vecs[1 + n_c:]

            best_i = 0
            best_sc = -1e9
            best_t_cos = 0.0
            for i, (t, b, fit) in enumerate(cands):
                tc = float(np.dot(q_vec, t_vecs[i]))
                bc = float(np.dot(q_vec, b_vecs[i]))
                sc = 0.72 * tc + 0.28 * bc + (0.06 if fit else 0.0)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
                    best_t_cos = tc

            chosen_t, chosen_b, chosen_fit = cands[best_i]
            cosines.append(max(0.0, best_t_cos))
            clean_fits.append(1.0 if chosen_fit else 0.0)
            if len(samples_out) < 5:
                samples_out.append({
                    "query": query,
                    "reference_title": str(row.title),
                    "title": chosen_t,
                    "body": chosen_b,
                    "cosine": round(max(0.0, best_t_cos), 4),
                })

    tokenizer.padding_side = prev_side
    metrics = {
        "val_mean_cosine": round(float(np.mean(cosines)), 4) if cosines else 0.0,
        "val_limit_compliance": round(float(np.mean(clean_fits)), 4) if clean_fits else 0.0,
    }
    return metrics, samples_out


def train(
    raw_dir: Path,
    out_dir: Path,
    epochs: int = 3,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 5e-5,
    max_samples: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    files = _find_ads_files(raw_dir)
    if not files:
        raise FileNotFoundError(
            f"Файлы объявлений (.xlsx/.xls/.csv) не найдены в {raw_dir}"
        )

    print(f"Найдены файлы объявлений ({len(files)}): {[f.name for f in files]}", flush=True)
    df = pd.concat([parse_ads_file(f) for f in files], ignore_index=True)
    df = df[df["context_phrase"].str.len() >= 3].copy()
    df["ctx_lemma"] = df["context_phrase"].map(lemmatize_phrase)
    df = df.drop_duplicates(subset=["ctx_lemma", "title"]).reset_index(drop=True)
    if max_samples > 0:
        df = df.head(max_samples).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    unique_lemmas = df["ctx_lemma"].unique().tolist()
    rng.shuffle(unique_lemmas)
    n_val_lemmas = max(16, int(len(unique_lemmas) * 0.15))
    val_lemmas = set(unique_lemmas[:n_val_lemmas])

    val_df = df[df["ctx_lemma"].isin(val_lemmas)].reset_index(drop=True)
    train_df = df[~df["ctx_lemma"].isin(val_lemmas)].reset_index(drop=True)
    print(f"Выборка: всего={len(df)} | train={len(train_df)} | val={len(val_df)}", flush=True)

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_GEN_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(BASE_GEN_MODEL)
    embedder = SentenceTransformer(settings.embedding_model_path, device="cpu")

    train_examples = _build_encoded_examples(train_df, tokenizer)
    val_examples = _build_encoded_examples(val_df, tokenizer)

    print("Замер качества базовой модели RuGPT-3 до обучения...", flush=True)
    ppl_before = _eval_perplexity(model, val_examples, tokenizer.pad_token_id)
    gen_before, samples_before = _eval_generation_quality(model, tokenizer, embedder, val_df)
    metrics_before = {"val_perplexity": ppl_before, **gen_before}
    print(f"До обучения: {metrics_before}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(train_examples) / batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / grad_accum)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(5, int(total_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t0 = time.perf_counter()
    epoch_losses: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_examples))
        losses: list[float] = []
        optimizer.zero_grad()
        num_batches = math.ceil(len(order) / batch_size)

        for b_idx in range(num_batches):
            idxs = order[b_idx * batch_size:(b_idx + 1) * batch_size]
            batch = [train_examples[int(i)] for i in idxs]
            inp, mask, lbls = _collate_batch(batch, tokenizer.pad_token_id)

            out = model(input_ids=inp, attention_mask=mask, labels=lbls)
            loss = out.loss / grad_accum
            loss.backward()
            losses.append(float(out.loss.item()))

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == num_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == num_batches:
                print(
                    f"Epoch {epoch}/{epochs} | batch {b_idx + 1}/{num_batches} | loss={np.mean(losses[-10:]):.4f}",
                    flush=True,
                )

        mean_loss = round(float(np.mean(losses)), 4)
        epoch_losses.append(mean_loss)
        print(f"Epoch {epoch}/{epochs} DONE | mean_loss={mean_loss}", flush=True)

    elapsed_sec = round(time.perf_counter() - t0, 1)

    print("Замер качества дообученной модели RuGPT-3...", flush=True)
    torch.manual_seed(seed)
    ppl_after = _eval_perplexity(model, val_examples, tokenizer.pad_token_id)
    gen_after, samples_after = _eval_generation_quality(model, tokenizer, embedder, val_df)
    metrics_after = {"val_perplexity": ppl_after, **gen_after}

    save_dir = out_dir / "rugpt3-ads-finetuned"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    comparisons = []
    for sb, sa in zip(samples_before, samples_after):
        comparisons.append({
            "query": sb["query"],
            "reference_title": sb["reference_title"],
            "before_title": sb["title"],
            "before_body": sb["body"],
            "before_cosine": sb["cosine"],
            "after_title": sa["title"],
            "after_body": sa["body"],
            "after_cosine": sa["cosine"],
        })

    report = {
        "base_model": BASE_GEN_MODEL,
        "saved_model_dir": str(save_dir),
        "source_files": [f.name for f in files],
        "total_ads": int(len(df)),
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "epochs": epochs,
        "epoch_losses": epoch_losses,
        "elapsed_seconds": elapsed_sec,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "sample_comparisons": comparisons,
    }
    (out_dir / "generator_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("/app/raw_data/generator"))
    parser.add_argument("--out-dir", type=Path, default=Path("/app/models_artifacts"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()
    train(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()