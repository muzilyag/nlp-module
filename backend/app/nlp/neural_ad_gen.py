from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.nlp.text_ops import yandex_char_len

TITLE_LIMIT = 56
BODY_LIMIT = 81

TITLE_RE = re.compile(r"Заголовок\s*:\s*(.+)", flags=re.IGNORECASE)
BODY_RE = re.compile(r"Текст\s*:\s*(.+)", flags=re.IGNORECASE)
SPECIAL_TOKENS_RE = re.compile(r"(?:</s>|<\|endoftext\|>|<s>|<pad>)", flags=re.IGNORECASE)
SPACES_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def format_prompt(query: str) -> str:
    return f"Запрос: {query.strip()}\nЗаголовок:"


def smart_trim(text: str, limit: int) -> tuple[str, bool]:
    clean = SPECIAL_TOKENS_RE.sub("", html.unescape(text))
    clean = SPACES_RE.sub(" ", clean).strip(" \t\r\n\"'«»—-")
    if not clean:
        return "", False
    if yandex_char_len(clean) <= limit:
        return clean, True

    words = clean.split(" ")
    acc: list[str] = []
    for w in words:
        candidate = " ".join(acc + [w])
        if yandex_char_len(candidate) <= limit:
            acc.append(w)
        else:
            break
    if acc:
        return " ".join(acc).rstrip(",;:-— "), False
    return clean[:limit].rstrip(), False


def parse_generated_ad(continuation: str, fallback_query: str) -> tuple[str, str, bool]:
    text = SPECIAL_TOKENS_RE.split(html.unescape(continuation), maxsplit=1)[0].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    raw_title = ""
    raw_body = ""

    if lines:
        first = TITLE_RE.sub(r"\1", lines[0]).strip()
        if "Текст:" in first:
            parts = first.split("Текст:", 1)
            raw_title = parts[0].strip()
            raw_body = parts[1].strip()
        else:
            raw_title = first

    for ln in lines[1:]:
        m_body = BODY_RE.search(ln)
        if m_body:
            raw_body = m_body.group(1).strip()
            break
        if ln.lower().startswith("запрос:"):
            break
        if not raw_body:
            raw_body = ln

    if raw_title and not raw_body:
        sent_parts = SENTENCE_SPLIT_RE.split(raw_title, maxsplit=1)
        if len(sent_parts) == 2 and len(sent_parts[0].strip()) >= 8 and len(sent_parts[1].strip()) >= 12:
            raw_title = sent_parts[0].strip()
            raw_body = sent_parts[1].strip()

    has_neural_title = bool(raw_title)
    has_neural_body = bool(raw_body)

    if not raw_title:
        raw_title = fallback_query.strip().capitalize()
    if not raw_body:
        raw_body = raw_title

    title, title_clean = smart_trim(raw_title, TITLE_LIMIT)
    body, body_clean = smart_trim(raw_body, BODY_LIMIT)
    if title and title[0].islower():
        title = title[0].upper() + title[1:]
    if body and body[0].islower():
        body = body[0].upper() + body[1:]

    is_clean = (
        has_neural_title
        and has_neural_body
        and title_clean
        and body_clean
        and len(title) >= 8
        and len(body) >= 15
    )
    return title, body, is_clean


class NeuralAdGenerator:
    def __init__(self, generator_model_path: str, embedding_model_path: str) -> None:
        self.generator_model_path = generator_model_path
        self.embedding_model_path = embedding_model_path
        self._tokenizer: Optional[Any] = None
        self._model: Optional[Any] = None
        self._embedder: Optional[SentenceTransformer] = None

    @property
    def model_short_name(self) -> str:
        return Path(self.generator_model_path).name

    def _ensure_loaded(self, embedder: Optional[SentenceTransformer] = None) -> SentenceTransformer:
        if self._tokenizer is None or self._model is None:
            tok = AutoTokenizer.from_pretrained(self.generator_model_path)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            mdl = AutoModelForCausalLM.from_pretrained(self.generator_model_path)
            mdl.eval()
            self._tokenizer = tok
            self._model = mdl

        if embedder is not None:
            return embedder
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_path, device="cpu")
        return self._embedder

    def generate_best_for_query(
        self,
        query: str,
        num_candidates: int = 4,
        temperature: float = 0.72,
        embedder: Optional[SentenceTransformer] = None,
    ) -> dict[str, Any]:
        active_embedder = self._ensure_loaded(embedder)
        assert self._tokenizer is not None
        assert self._model is not None

        prompt = format_prompt(query)
        enc = self._tokenizer(prompt, return_tensors="pt")
        prompt_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self._model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=64,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                temperature=temperature,
                repetition_penalty=1.18,
                num_return_sequences=num_candidates,
                pad_token_id=self._tokenizer.eos_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        candidates: list[dict[str, Any]] = []
        for seq in outputs:
            cont = self._tokenizer.decode(seq[prompt_len:], skip_special_tokens=False)
            title, body, clean_fit = parse_generated_ad(cont, query)
            if not title or not body:
                continue
            candidates.append({
                "title": title,
                "body_text": body,
                "clean_fit": clean_fit,
            })

        if not candidates:
            title, _ = smart_trim(query.strip().capitalize(), TITLE_LIMIT)
            candidates.append({"title": title, "body_text": title, "clean_fit": False})

        n = len(candidates)
        batch_texts = [query] + [c["title"] for c in candidates] + [c["body_text"] for c in candidates]
        all_vecs = active_embedder.encode(batch_texts, normalize_embeddings=True, show_progress_bar=False)
        q_vec = all_vecs[0]
        t_vecs = all_vecs[1:1 + n]
        b_vecs = all_vecs[1 + n:]

        best_idx = 0
        best_score = -1e9
        best_title_cos = 0.0

        for idx, cand in enumerate(candidates):
            t_cos = float(np.dot(q_vec, t_vecs[idx]))
            b_cos = float(np.dot(q_vec, b_vecs[idx]))
            fit_bonus = 0.08 if cand["clean_fit"] else 0.0
            distinct_penalty = -0.25 if cand["title"].lower() == cand["body_text"].lower() else 0.0
            score = 0.72 * t_cos + 0.28 * b_cos + fit_bonus + distinct_penalty
            if score > best_score:
                best_score = score
                best_idx = idx
                best_title_cos = t_cos

        chosen = candidates[best_idx]
        return {
            "title": chosen["title"],
            "title_len": yandex_char_len(chosen["title"]),
            "body_text": chosen["body_text"],
            "body_len": yandex_char_len(chosen["body_text"]),
            "title_centroid_cosine": round(max(0.0, best_title_cos), 4),
            "clean_fit": chosen["clean_fit"],
            "candidates_evaluated": len(candidates),
            "mode_used": f"neural ({self.model_short_name}, best-of-{len(candidates)})",
        }

    def generate_for_clusters(
        self,
        clusters: dict[int, dict[str, Any]],
        max_clusters: int = 20,
        embedder: Optional[SentenceTransformer] = None,
    ) -> list[dict[str, Any]]:
        sorted_items = sorted(clusters.items(), key=lambda kv: kv[1]["size"], reverse=True)[:max_clusters]
        n_cand = 4 if len(sorted_items) <= 8 else 2
        drafts: list[dict[str, Any]] = []
        for cid, info in sorted_items:
            centroid = str(info["centroid_phrase"])
            res = self.generate_best_for_query(centroid, num_candidates=n_cand, embedder=embedder)
            drafts.append({
                "cluster_id": cid,
                "cluster_size": int(info["size"]),
                "centroid_phrase": centroid,
                "title": res["title"],
                "title_len": res["title_len"],
                "body_text": res["body_text"],
                "body_len": res["body_len"],
                "title_centroid_cosine": res["title_centroid_cosine"],
                "mode_used": res["mode_used"],
            })
        return drafts