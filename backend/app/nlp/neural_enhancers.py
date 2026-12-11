from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from app.nlp.entities import Keyword
from app.nlp.text_ops import get_morph, lemmatize_phrase, strip_stopwords_for_embedding

REGION_GROUPS: dict[str, set[str]] = {
    "москва": {"москва", "мск", "подмосковье", "московская", "московский", "мо"},
    "санкт-петербург": {"санкт-петербург", "петербург", "спб", "питер", "ленинградская", "ло"},
    "екатеринбург": {"екатеринбург", "екб", "свердловская", "свердловский", "урал"},
    "липецк": {"липецк", "липецкая", "липецкий", "елец"},
    "воронеж": {"воронеж", "врн", "воронежская", "воронежский"},
    "орел": {"орел", "орёл", "орловская", "орловский"},
    "новосибирск": {"новосибирск", "нск", "новосибирская", "новосибирский"},
    "нижний новгород": {"нижний новгород", "нн", "нижегородская", "нижегородский"},
    "краснодар": {"краснодар", "крд", "краснодарский", "кубань"},
    "казань": {"казань", "татарстан", "казанский"},
    "ростов-на-дону": {"ростов-на-дону", "ростов", "ростовская", "рнд"},
    "челябинск": {"челябинск", "члб", "челябинская"},
    "самара": {"самара", "самарская", "самарский"},
    "уфа": {"уфа", "башкортостан", "башкирия"},
    "пермь": {"пермь", "пермский"},
    "тюмень": {"тюмень", "тюменская"},
    "красноярск": {"красноярск", "красноярский"},
    "белгород": {"белгород", "белгородская"},
    "тамбов": {"тамбов", "тамбовская"},
    "курск": {"курск", "курская"},
    "тула": {"тула", "тульская"},
    "рязань": {"рязань", "рязанская"},
    "калуга": {"калуга", "калужская"},
    "брянск": {"брянск", "брянская"},
    "ярославль": {"ярославль", "ярославская"},
    "волгоград": {"волгоград", "волгоградская"},
    "саратов": {"саратов", "саратовская"},
    "омск": {"омск", "омская"},
    "ульяновск": {"ульяновск", "ульяновская"},
    "пенза": {"пенза", "пензенская"},
    "ижевск": {"ижевск", "удмуртия"},
    "сочи": {"сочи"},
    "калининград": {"калининград", "калининградская"},
    "иркутск": {"иркутск", "иркутская"},
    "тольятти": {"тольятти"},
}

NATIONWIDE_TOKENS = frozenset({"россия", "рф", "российский", "россии", "страна", "снг"})
GEO_LEMMAS = (
    frozenset(tok for g in REGION_GROUPS.values() for tok in g)
    | NATIONWIDE_TOKENS
    | frozenset({"область", "край", "республика", "город", "г"})
)
GEO_PREPOSITIONS = frozenset({"в", "во", "по", "из", "на", "г", "г."})

WORD_TOKEN_RE = re.compile(r"[а-яёА-ЯЁa-zA-Z0-9]+(?:-[а-яёА-ЯЁa-zA-Z0-9]+)*")
LATIN_OR_DIGIT_RE = re.compile(r"[a-zA-Z0-9]")

NEG_START_RE = re.compile(
    r"^(?:(?:мы\s+|компания\s+)?не\s+[а-яё]+|без\s+|кроме\s+|исключая\s+|за\s+исключением\s+|нет\s+)",
    flags=re.IGNORECASE,
)
CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;]+|(?:,\s*|\s+и\s+|\s+а\s+также\s+)(?=(?:(?:мы\s+|компания\s+)?не\s+[а-яё]+|без\s+|кроме\s+|исключая\s+|за\s+исключением\s+|нет\s+))",
    flags=re.IGNORECASE,
)
NEG_PREFIX_RE = re.compile(
    r"^(?:мы\s+|компания\s+)?(?:(?:не\s+(?:занимаемся|делаем|продаем|продаём|работаем|оказываем|лечим|выполняем|предоставляем|принимаем|осуществляем|предлагаем|ставим|устанавливаем|выкупаем|обслуживаем|берем|берём|торгуем)\s*)|(?:не\s+)|(?:без\s+)|(?:кроме\s+)|(?:исключая\s+)|(?:за\s+исключением\s+)|(?:нет\s+))",
    flags=re.IGNORECASE,
)


def strip_geo_tokens(phrase: str) -> str:
    tokens = phrase.strip().split()
    if len(tokens) <= 1:
        return phrase.strip()
    kept: list[str] = []
    for tok in tokens:
        clean_tok = tok.strip(",.!?;:()[]\"'«»").lower().replace("ё", "е")
        if not clean_tok:
            continue
        lemma = lemmatize_phrase(clean_tok).replace("ё", "е")
        if clean_tok in GEO_LEMMAS or lemma in GEO_LEMMAS:
            if kept and kept[-1].lower().strip(".,") in GEO_PREPOSITIONS:
                kept.pop()
            continue
        kept.append(tok)
    while kept and kept[-1].lower().strip(".,") in GEO_PREPOSITIONS:
        kept.pop()
    res = " ".join(kept).strip()
    return res if len(res) >= 2 else phrase.strip()


def _canonical_region_keys(text: str) -> set[str]:
    norm = text.lower().replace("ё", "е")
    tokens = set(re.findall(r"[а-яa-z-]+", norm))
    lemmas = set(lemmatize_phrase(norm).replace("ё", "е").split())
    all_toks = tokens | lemmas
    return {canon for canon, aliases in REGION_GROUPS.items() if canon in norm or (all_toks & aliases)}


def normalize_region_canonical(raw_name: str) -> Optional[str]:
    cleaned = re.sub(r"[^А-ЯЁа-яё\s-]", " ", raw_name).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return None
    keys = _canonical_region_keys(cleaned)
    return next(iter(sorted(keys)), None)


def _split_business_context(text: str) -> tuple[str, list[tuple[str, str]]]:
    parts = [p.strip(" ,.;:-") for p in CLAUSE_SPLIT_RE.split(text) if p and p.strip(" ,.;:-")]
    pos_parts: list[str] = []
    neg_clauses: list[tuple[str, str]] = []
    for p in parts:
        if NEG_START_RE.match(p):
            core = NEG_PREFIX_RE.sub("", p).strip(" ,.;:-")
            if core:
                neg_clauses.append((p, core))
        else:
            pos_parts.append(p)
    pos_text = ". ".join(pos_parts).strip()
    return pos_text, neg_clauses


class NliContextFilter:
    def __init__(self, nli_model_path: str, embedding_model_path: str) -> None:
        self.nli_model_path = nli_model_path
        self.embedding_model_path = embedding_model_path
        self._tokenizer: Optional[Any] = None
        self._model: Optional[Any] = None
        self._embedder: Optional[SentenceTransformer] = None
        self._idx_entailment: Optional[int] = None

    @property
    def model_short_name(self) -> str:
        return Path(self.nli_model_path).name

    def _ensure_loaded(self) -> None:
        if self._tokenizer is None or self._model is None:
            tok = AutoTokenizer.from_pretrained(self.nli_model_path)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.nli_model_path)
            mdl.eval()
            id2label = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()}
            for idx, lbl in id2label.items():
                if "entail" in lbl and "not_entail" not in lbl and "non_entail" not in lbl:
                    self._idx_entailment = idx
            self._tokenizer = tok
            self._model = mdl

    def _get_embedder(self, engine_obj: Any = None) -> SentenceTransformer:
        for attr in ("_embedder", "embedder", "model", "_model"):
            cand = getattr(engine_obj, attr, None)
            if isinstance(cand, SentenceTransformer):
                return cand
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_path, device="cpu")
        return self._embedder

    def _nli_entailment_batch(
        self,
        premises: list[str],
        hypotheses: list[str],
        batch_size: int = 32,
    ) -> list[float]:
        assert self._tokenizer is not None
        assert self._model is not None
        if self._idx_entailment is None or not premises:
            return [0.0] * len(premises)

        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(premises), batch_size):
                enc = self._tokenizer(
                    premises[start:start + batch_size],
                    hypotheses[start:start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                probs = torch.softmax(self._model(**enc).logits, dim=-1).cpu().numpy()
                scores.extend(float(p[self._idx_entailment]) for p in probs)
        return scores

    def find_minus_candidates(
        self,
        business_context: str,
        kw_entities: list[Keyword],
        embeddings: np.ndarray,
        clustered_keywords: list[Keyword],
        engine_obj: Any = None,
        start_rec_id: int = 1,
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        raw_ctx = business_context.strip()
        if not raw_ctx:
            return []

        targets = [kw for kw in kw_entities if not kw.is_minus and not kw.isMinusCandidate]
        if not targets:
            return []

        self._ensure_loaded()
        embedder = self._get_embedder(engine_obj)

        pos_ctx, neg_clauses = _split_business_context(raw_ctx)
        pos_clean = strip_stopwords_for_embedding(pos_ctx) if pos_ctx else ""
        pos_lemmas = set(pos_clean.split()) if pos_clean else set()

        emb_by_id: dict[int, np.ndarray] = {}
        if embeddings.shape[0] == len(clustered_keywords) and embeddings.shape[0] > 0:
            for kw, vec in zip(clustered_keywords, embeddings):
                emb_by_id[kw.id] = vec

        missing_kws = [kw for kw in targets if kw.id not in emb_by_id]
        if missing_kws:
            missing_texts = [strip_stopwords_for_embedding(kw.phrase) for kw in missing_kws]
            missing_vecs = embedder.encode(
                missing_texts,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for kw, vec in zip(missing_kws, missing_vecs):
                emb_by_id[kw.id] = vec

        offer_vec = (
            embedder.encode([pos_clean], normalize_embeddings=True, show_progress_bar=False)[0]
            if pos_clean
            else None
        )

        # 1. Быстрая проверка по контрастивным терминам ограничений (до запуска NLI)
        neg_term_to_clause: dict[str, str] = {}
        for raw_neg, core in neg_clauses:
            for tok in strip_stopwords_for_embedding(core).split():
                if tok not in pos_lemmas:
                    neg_term_to_clause.setdefault(tok, raw_neg)

        neg_terms = list(neg_term_to_clause.keys())
        kw_tokens_by_id: dict[int, list[str]] = {
            kw.id: [t for t in strip_stopwords_for_embedding(kw.phrase).split() if t not in pos_lemmas]
            for kw in targets
        }

        tok_vec_map: dict[str, np.ndarray] = {}
        neg_mat: Optional[np.ndarray] = None
        if neg_terms:
            unique_kw_toks = sorted({t for toks in kw_tokens_by_id.values() for t in toks})
            vocab_to_encode = list(dict.fromkeys(neg_terms + unique_kw_toks))
            vecs = embedder.encode(vocab_to_encode, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            tok_vec_map = dict(zip(vocab_to_encode, vecs))
            neg_mat = np.vstack([tok_vec_map[nt] for nt in neg_terms])

        cos_pos_by_id: dict[int, float] = {
            kw.id: (float(np.dot(emb_by_id[kw.id], offer_vec)) if offer_vec is not None else 1.0)
            for kw in targets
        }

        contrastive_match: dict[int, str] = {}
        if neg_terms and neg_mat is not None:
            for kw in targets:
                kw_toks = kw_tokens_by_id.get(kw.id, [])
                matched_reason = ""
                for kt in kw_toks:
                    if kt in neg_term_to_clause:
                        matched_reason = f"совпадение с ограничением «{neg_term_to_clause[kt]}» по слову «{kt}»"
                        break
                if not matched_reason and kw_toks:
                    kw_mat = np.vstack([tok_vec_map[kt] for kt in kw_toks])
                    sims = kw_mat @ neg_mat.T
                    best_flat = int(np.argmax(sims))
                    best_sim = float(sims.flat[best_flat])
                    if best_sim >= 0.85:
                        k_i, n_i = divmod(best_flat, len(neg_terms))
                        matched_reason = (
                            f"семантическое совпадение с ограничением «{neg_term_to_clause[neg_terms[n_i]]}» "
                            f"(«{kw_toks[k_i]}» ~ «{neg_terms[n_i]}», cosine={best_sim:.2f})"
                        )
                if matched_reason:
                    contrastive_match[kw.id] = matched_reason

        # 2. NLI entailment: уникальные несовпавшие фразы -> запрещенные темы
        neg_nli_by_phrase: dict[str, tuple[float, str]] = {}
        if neg_clauses:
            unique_for_neg = list(dict.fromkeys(kw.phrase for kw in targets if kw.id not in contrastive_match))
            if unique_for_neg:
                pair_premises: list[str] = []
                pair_hyps: list[str] = []
                pair_meta: list[tuple[str, str]] = []
                for phrase in unique_for_neg:
                    for raw_neg, core in neg_clauses:
                        pair_premises.append(phrase)
                        pair_hyps.append(core)
                        pair_meta.append((phrase, raw_neg))
                scores = self._nli_entailment_batch(pair_premises, pair_hyps, batch_size)
                for (phrase, raw_neg), sc in zip(pair_meta, scores):
                    prev = neg_nli_by_phrase.get(phrase)
                    if prev is None or sc > prev[0]:
                        neg_nli_by_phrase[phrase] = (sc, raw_neg)

        # 3. NLI entailment для оффтопа: только уникальные фразы с низким cosine (< 0.34)
        pos_ent_by_phrase: dict[str, float] = {}
        if pos_ctx and offer_vec is not None:
            unique_low_cos = list(dict.fromkeys(
                kw.phrase
                for kw in targets
                if kw.id not in contrastive_match
                and neg_nli_by_phrase.get(kw.phrase, (0.0, ""))[0] < 0.85
                and cos_pos_by_id[kw.id] < 0.34
            ))
            if unique_low_cos:
                pos_scores = self._nli_entailment_batch([pos_ctx] * len(unique_low_cos), unique_low_cos, batch_size)
                pos_ent_by_phrase = dict(zip(unique_low_cos, pos_scores))

        new_recs: list[dict[str, Any]] = []
        rec_id = start_rec_id

        for kw in targets:
            matched_reason = contrastive_match.get(kw.id, "")
            if not matched_reason and kw.phrase in neg_nli_by_phrase:
                nli_sc, raw_neg = neg_nli_by_phrase[kw.phrase]
                if nli_sc >= 0.85:
                    matched_reason = f"NLI-соответствие ограничению «{raw_neg}» (P(entailment)={nli_sc:.2f})"

            if matched_reason:
                kw.isMinusCandidate = True
                new_recs.append({
                    "id": rec_id,
                    "adgroupId": kw.adgroup_id,
                    "recType": "Кандидат в минус-слова (NLI)",
                    "problem": f"Запрос «{kw.phrase}» противоречит описанию бизнеса: {matched_reason}.",
                    "action": f"Исключить запрос «{kw.phrase}» или добавить соответствующие минус-слова.",
                })
                rec_id += 1
                continue

            cos_pos = cos_pos_by_id[kw.id]
            p_ent_pos = pos_ent_by_phrase.get(kw.phrase, 0.0)
            if offer_vec is not None and cos_pos < 0.34 and p_ent_pos < 0.15:
                kw.isMinusCandidate = True
                new_recs.append({
                    "id": rec_id,
                    "adgroupId": kw.adgroup_id,
                    "recType": "Кандидат в минус-слова (NLI)",
                    "problem": (
                        f"Запрос «{kw.phrase}» не соответствует тематике бизнеса "
                        f"(cosine={cos_pos:.2f}, P(entailment)={p_ent_pos:.2f})."
                    ),
                    "action": f"Проверить релевантность «{kw.phrase}» и при необходимости отправить в минус-слова.",
                })
                rec_id += 1

        return new_recs


class NeuralSpellChecker:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._tokenizer: Optional[Any] = None
        self._model: Optional[Any] = None
        self._morph = get_morph()

    @property
    def model_short_name(self) -> str:
        return Path(self.model_path).name

    def _ensure_loaded(self) -> None:
        if self._tokenizer is None or self._model is None:
            tok = AutoTokenizer.from_pretrained(self.model_path)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
            mdl.eval()
            self._tokenizer = tok
            self._model = mdl

    def _correct_unique_texts(self, texts: list[str], batch_size: int = 16) -> dict[str, str]:
        unique = list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))
        if not unique:
            return {}
        self._ensure_loaded()
        assert self._tokenizer is not None
        assert self._model is not None

        mapping: dict[str, str] = {}
        with torch.no_grad():
            for start in range(0, len(unique), batch_size):
                batch = unique[start:start + batch_size]
                enc = self._tokenizer(
                    batch,
                    max_length=128,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                out = self._model.generate(
                    **enc,
                    max_new_tokens=96,
                    num_beams=2,
                )
                decoded = self._tokenizer.batch_decode(out, skip_special_tokens=True)
                for src, dst in zip(batch, decoded):
                    mapping[src] = dst.strip()
        return mapping

    def _extract_context_whitelist(self, business_context: str) -> set[str]:
        if not business_context.strip():
            return set()
        allowed: set[str] = set()
        for tok in WORD_TOKEN_RE.findall(business_context):
            low = tok.lower().replace("ё", "е")
            if len(low) >= 2:
                allowed.add(low)
                allowed.add(lemmatize_phrase(low).replace("ё", "е"))
        return allowed

    def _is_known_word(self, word: str) -> bool:
        low = word.lower()
        if "-" in low:
            parts = [p for p in low.split("-") if p]
            return bool(parts) and all(self._morph.word_is_known(p) for p in parts)
        return bool(self._morph.word_is_known(low))

    def _should_skip_token(self, token: str, context_whitelist: set[str]) -> bool:
        if len(token) <= 2 or token.isupper() or LATIN_OR_DIGIT_RE.search(token):
            return True
        low = token.lower().replace("ё", "е")
        return low in context_whitelist or lemmatize_phrase(low).replace("ё", "е") in context_whitelist

    def _diff_spelling_errors(
        self,
        original: str,
        corrected: str,
        context_whitelist: set[str],
    ) -> list[tuple[str, Optional[str]]]:
        orig_tokens = WORD_TOKEN_RE.findall(original)
        corr_tokens = WORD_TOKEN_RE.findall(corrected)
        if not orig_tokens or not corr_tokens:
            return []

        orig_norm = [t.lower().replace("ё", "е") for t in orig_tokens]
        corr_norm = [t.lower().replace("ё", "е") for t in corr_tokens]
        sm = difflib.SequenceMatcher(None, orig_norm, corr_norm)

        errors: list[tuple[str, Optional[str]]] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "replace":
                continue
            orig_len = i2 - i1
            corr_len = j2 - j1
            if orig_len == corr_len:
                for o_idx, c_idx in zip(range(i1, i2), range(j1, j2)):
                    if orig_norm[o_idx] == corr_norm[c_idx]:
                        continue
                    w_orig = orig_tokens[o_idx]
                    w_corr = corr_tokens[c_idx]
                    if self._should_skip_token(w_orig, context_whitelist):
                        continue
                    if self._is_known_word(w_orig):
                        continue
                    suggestion: Optional[str] = w_corr if self._is_known_word(w_corr) else None
                    errors.append((w_orig, suggestion))
            elif 1 <= orig_len <= 2 and 1 <= corr_len <= 2:
                span_orig_tokens = orig_tokens[i1:i2]
                span_corr_tokens = corr_tokens[j1:j2]
                if all(self._should_skip_token(t, context_whitelist) for t in span_orig_tokens):
                    continue
                if all(self._is_known_word(t) for t in span_orig_tokens):
                    continue
                if not all(self._is_known_word(t) for t in span_corr_tokens):
                    continue
                span_orig = " ".join(span_orig_tokens)
                span_corr = " ".join(span_corr_tokens)
                if span_orig.lower().replace("ё", "е") != span_corr.lower().replace("ё", "е"):
                    errors.append((span_orig, span_corr))
        return errors

    def check_ads(
        self,
        ads_out: list[dict[str, Any]],
        business_context: str = "",
    ) -> list[dict[str, Any]]:
        all_texts: list[str] = []
        for ad in ads_out:
            if ad.get("title"):
                all_texts.append(str(ad["title"]))
            if ad.get("bodyText"):
                all_texts.append(str(ad["bodyText"]))

        corrected_map = self._correct_unique_texts(all_texts)
        whitelist = self._extract_context_whitelist(business_context)
        warnings: list[dict[str, Any]] = []

        for ad in ads_out:
            ad_id = int(ad["id"])
            for field_key, element_label in (("title", "Заголовок"), ("bodyText", "Текст объявления")):
                src = str(ad.get(field_key) or "").strip()
                if not src:
                    continue
                dst = corrected_map.get(src, src)
                for w_orig, w_corr in self._diff_spelling_errors(src, dst, whitelist):
                    if w_corr:
                        desc = f"Возможная опечатка «{w_orig}» -> рекомендуется «{w_corr}»."
                    else:
                        desc = f"Возможная опечатка «{w_orig}» (требуется проверка вручную)."
                    warnings.append({
                        "adId": ad_id,
                        "warningType": "Орфография",
                        "adElement": element_label,
                        "description": desc,
                    })
        return warnings