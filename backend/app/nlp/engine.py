from __future__ import annotations

import inspect
import re
import time
from collections import defaultdict, namedtuple
from datetime import date
from typing import Any, Optional

if not hasattr(inspect, "getargspec"):
    _ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def _compat_getargspec(func: Any) -> Any:
        spec = inspect.getfullargspec(func)
        return _ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    setattr(inspect, "getargspec", _compat_getargspec)

import numpy as np

from app.nlp.clustering import (
    compute_cluster_metrics,
    deduplicate_semantic_clones,
    l2_normalize,
    run_agglomerative,
    sweep_thresholds,
)
from app.nlp.entities import Ad, AuditWarning, Keyword, MLRecommendation
from app.nlp.neural_enhancers import REGION_GROUPS, normalize_region_canonical
from app.nlp.text_ops import (
    CYRILLIC_WORD_RE,
    lemma_set,
    lemmatize_phrase,
    normalize_token,
    phrase_metadata,
    preprocess_phrase,
    strip_stopwords_for_embedding,
)

INFO_STOP_MARKERS = (
    "своими руками", "фото", "реферат", "бу", "б у", "авито",
    "видео", "инструкция", "чертеж", "схема", "скачать", "отзывы", "форум",
    "самостоятельно", "как сделать", "курсовая", "википедия", "поделка",
)

GEO_TOKEN_TO_CANON: dict[str, str] = {
    alias: canon
    for canon, aliases in REGION_GROUPS.items()
    for alias in aliases
    if len(alias) >= 3 and " " not in alias
}

RUSSIAN_MONTHS = {
    "январь": 1, "января": 1, "янв": 1, "февраль": 2, "февраля": 2, "фев": 2,
    "март": 3, "марта": 3, "мар": 3, "апрель": 4, "апреля": 4, "апр": 4,
    "май": 5, "мая": 5, "июнь": 6, "июня": 6, "июн": 6,
    "июль": 7, "июля": 7, "июл": 7, "август": 8, "августа": 8, "авг": 8,
    "сентябрь": 9, "сентября": 9, "сен": 9, "октябрь": 10, "октября": 10, "окт": 10,
    "ноябрь": 11, "ноября": 11, "ноя": 11, "декабрь": 12, "декабря": 12, "дек": 12,
}

NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})\b")
VERBAL_DATE_RE = re.compile(
    rf"\b(\d{{1,2}})\s+({'|'.join(RUSSIAN_MONTHS.keys())})(?:\s+(\d{{4}}))?\b",
    flags=re.IGNORECASE,
)


def _build_stop_marker_regex() -> re.Pattern[str]:
    terms = sorted(
        {m for m in INFO_STOP_MARKERS} | {lemmatize_phrase(m) for m in INFO_STOP_MARKERS},
        key=len,
        reverse=True,
    )
    return re.compile(rf"(?:^|\s)({'|'.join(re.escape(t) for t in terms if t)})(?=\s|$)")


class NlpSemanticsEngine:
    EMBEDDING_MODEL_NAME = "cointegrated/rubert-tiny2"

    def __init__(
        self,
        clusterThreshold: float = 0.75,
        embeddingModelPath: Optional[str] = None,
    ) -> None:
        self.clusterThreshold: float = float(clusterThreshold)
        self.embeddingModelPath: str = embeddingModelPath or self.EMBEDDING_MODEL_NAME
        self._stop_marker_re = _build_stop_marker_regex()

        self._embedder: Any = None
        self._natasha_ready: bool = False
        self._segmenter: Any = None
        self._morph_vocab: Any = None
        self._morph_tagger: Any = None
        self._ner_tagger: Any = None
        self._dates_extractor: Any = None
        self._addr_extractor: Any = None

    def _ensure_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.embeddingModelPath, device="cpu")
        return self._embedder

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 312), dtype=np.float32)
        embs = self._ensure_embedder().encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embs, dtype=np.float32)

    def _ensure_natasha(self) -> None:
        if self._natasha_ready:
            return
        from natasha import (
            AddrExtractor,
            DatesExtractor,
            MorphVocab,
            NewsEmbedding,
            NewsMorphTagger,
            NewsNERTagger,
            Segmenter,
        )

        self._segmenter = Segmenter()
        self._morph_vocab = MorphVocab()
        emb = NewsEmbedding()
        self._morph_tagger = NewsMorphTagger(emb)
        self._ner_tagger = NewsNERTagger(emb)
        self._dates_extractor = DatesExtractor(self._morph_vocab)
        self._addr_extractor = AddrExtractor(self._morph_vocab)
        self._natasha_ready = True

    def preprocessPhrase(self, text: str) -> dict[str, Any]:
        return phrase_metadata(text)

    def lemmatizePhrase(self, text: str) -> str:
        return lemmatize_phrase(text)

    def _enrich_keywords(self, keywords: list[Keyword]) -> tuple[list[Keyword], list[Keyword]]:
        positives: list[Keyword] = []
        negatives: list[Keyword] = []
        for kw in keywords:
            clean, is_minus, is_exact = preprocess_phrase(kw.phrase)
            kw.clean_phrase = clean
            kw.is_exact_match = is_exact
            if is_minus:
                kw.is_minus = True
            if not kw.lemma:
                kw.lemma = lemmatize_phrase(kw.phrase)
            if kw.is_minus:
                negatives.append(kw)
            else:
                positives.append(kw)
        return positives, negatives

    def clusterKeywords(
        self,
        keywords: list[Keyword],
        dedup_clones: bool = True,
        clone_threshold: float = 0.96,
        threshold: Optional[float] = None,
        auto_threshold: bool = False,
    ) -> dict[str, Any]:
        base_thr = float(self.clusterThreshold if threshold is None else threshold)
        positives, negatives = self._enrich_keywords(keywords)
        for kw in positives:
            kw.setClusterGroupId(0)
        for neg in negatives:
            neg.setClusterGroupId(0)

        if not positives:
            return {
                "clusters": {},
                "embeddings": np.empty((0, 312), dtype=np.float32),
                "clustered_keywords": [],
                "labels": [],
                "removed_clones_count": 0,
                "metrics": {
                    "threshold": base_thr,
                    "n_clusters": 0,
                    "silhouette": None,
                    "davies_bouldin": None,
                    "calinski_harabasz": None,
                },
                "threshold_sweep": [],
                "optimal_threshold": base_thr,
            }

        texts = [strip_stopwords_for_embedding(kw.phrase) for kw in positives]
        all_embs = self._encode_texts(texts)

        if dedup_clones and len(positives) > 1:
            keep_mask = deduplicate_semantic_clones(all_embs, threshold=clone_threshold)
            active_kws = [kw for kw, keep in zip(positives, keep_mask) if keep]
            embeddings = all_embs[keep_mask]
            removed_clones = int((~keep_mask).sum())
        else:
            active_kws = positives
            embeddings = all_embs
            removed_clones = 0

        threshold_sweep, optimal_threshold, labels_by_thr = sweep_thresholds(embeddings, base_thr)
        effective_thr = optimal_threshold if auto_threshold else base_thr
        labels = labels_by_thr.get(round(effective_thr, 2))
        if labels is None:
            labels = run_agglomerative(embeddings, effective_thr)
        metrics = {
            "threshold": effective_thr,
            "n_clusters": len(set(labels.tolist())),
            **compute_cluster_metrics(embeddings, labels),
        }

        groups: dict[int, list[tuple[Keyword, np.ndarray]]] = defaultdict(list)
        for kw, emb, lbl in zip(active_kws, embeddings, labels):
            cid = int(lbl)
            kw.setClusterGroupId(cid)
            groups[cid].append((kw, emb))

        clusters: dict[int, dict[str, Any]] = {}
        for cid, items in sorted(groups.items()):
            c_kws = [x[0] for x in items]
            c_embs = np.vstack([x[1] for x in items])
            centroid_vec = l2_normalize(c_embs.mean(axis=0))
            sims = c_embs @ centroid_vec
            centroid_kw = c_kws[int(np.argmax(sims))]
            clusters[cid] = {
                "cluster_id": cid,
                "centroid_phrase": centroid_kw.clean_phrase or centroid_kw.phrase,
                "centroid_lemma": centroid_kw.lemma,
                "centroid_embedding": centroid_vec,
                "mean_cohesion": round(float(np.mean(sims)), 4),
                "size": len(c_kws),
                "adgroup_ids": sorted({kw.adgroup_id for kw in c_kws}),
                "keywords": c_kws,
            }

        if dedup_clones and removed_clones > 0 and clusters:
            centroids_matrix = np.vstack([c["centroid_embedding"] for c in clusters.values()])
            cids = list(clusters.keys())
            for kw, emb in zip(positives, all_embs):
                if kw.clusterGroupId == 0:
                    kw.setClusterGroupId(cids[int(np.argmax(centroids_matrix @ emb))])

        result = {
            "clusters": clusters,
            "embeddings": embeddings,
            "clustered_keywords": active_kws,
            "labels": [int(x) for x in labels.tolist()],
            "removed_clones_count": removed_clones,
            "metrics": metrics,
            "threshold_sweep": threshold_sweep,
            "optimal_threshold": optimal_threshold,
        }
        return result

    def _find_stop_marker(self, kw: Keyword) -> Optional[str]:
        match = self._stop_marker_re.search(kw.clean_phrase) or self._stop_marker_re.search(kw.lemma)
        return match.group(1) if match else None

    def findMinusWordConflicts(
        self,
        keywords: list[Keyword],
        use_cluster_outlier_heuristic: bool = True,
        cluster_result: Optional[dict[str, Any]] = None,
    ) -> list[MLRecommendation]:
        positives, negatives = self._enrich_keywords(keywords)
        recommendations: list[MLRecommendation] = []
        rec_id = 1

        pos_by_group: dict[int, list[Keyword]] = defaultdict(list)
        neg_by_group: dict[int, list[Keyword]] = defaultdict(list)
        for kw in positives:
            pos_by_group[kw.adgroup_id].append(kw)
        for kw in negatives:
            neg_by_group[kw.adgroup_id].append(kw)

        for adgroup_id, pos_list in sorted(pos_by_group.items()):
            neg_list = neg_by_group.get(adgroup_id)
            if not neg_list:
                continue
            inverted: dict[str, set[int]] = defaultdict(set)
            for idx, pos in enumerate(pos_list):
                for tok in lemma_set(pos.phrase):
                    inverted[tok].add(idx)

            for neg in neg_list:
                neg_lemmas = lemma_set(neg.phrase)
                if not neg_lemmas:
                    continue
                postings = [inverted.get(tok) for tok in neg_lemmas]
                if any(p is None for p in postings):
                    continue
                matched = set.intersection(*[p for p in postings if p is not None])
                for idx in sorted(matched):
                    pos = pos_list[idx]
                    recommendations.append(
                        MLRecommendation(
                            id=rec_id,
                            adgroup_id=adgroup_id,
                            recType="Конфликт минус-слова",
                            proposedAction=(
                                f"Минус-слово «{neg.phrase}» блокирует показ ключевой фразы "
                                f"«{pos.phrase}» (ID={pos.id})||Удалить минус-слово «{neg.phrase}» из списка группы"
                            ),
                        )
                    )
                    rec_id += 1

        max_sim_by_kw_id: dict[int, float] = {}
        if use_cluster_outlier_heuristic and cluster_result and cluster_result.get("clusters"):
            commercial_vecs = [
                cl["centroid_embedding"]
                for cl in cluster_result["clusters"].values()
                if cl["size"] >= 3
                and sum(1 for k in cl["keywords"] if self._find_stop_marker(k) is None) >= 2
            ]
            if commercial_vecs:
                comm_matrix = np.vstack(commercial_vecs)
                c_kws = cluster_result["clustered_keywords"]
                c_embs = cluster_result["embeddings"]
                if len(c_kws) > 0:
                    max_sims = np.max(c_embs @ comm_matrix.T, axis=1)
                    max_sim_by_kw_id = {kw.id: float(sim) for kw, sim in zip(c_kws, max_sims)}

        seen_ids: set[int] = set()
        for pos in positives:
            reasons: list[str] = []
            marker = self._find_stop_marker(pos)
            if marker:
                reasons.append(f"содержит нецелевой маркер «{marker}»")
            sim = max_sim_by_kw_id.get(pos.id)
            if sim is not None and sim < 0.62:
                reasons.append(f"семантически удалена от коммерческих кластеров (cosine={sim:.2f})")
            if reasons and pos.id not in seen_ids:
                pos.markAsMinusCandidate()
                seen_ids.add(pos.id)
                recommendations.append(
                    MLRecommendation(
                        id=rec_id,
                        adgroup_id=pos.adgroup_id,
                        recType="Кандидат в минус-слова",
                        proposedAction=(
                            f"Фраза «{pos.phrase}» (ID={pos.id}) {'; '.join(reasons)}||"
                            f"Добавить минус-слово «-{marker or pos.clean_phrase}» на уровень группы"
                        ),
                    )
                )
                rec_id += 1

        return recommendations

    def _extract_geo_mentions(self, text: str) -> list[tuple[str, str]]:
        self._ensure_natasha()
        from natasha import Doc

        found: dict[str, str] = {}
        doc = Doc(text)
        doc.segment(self._segmenter)
        doc.tag_morph(self._morph_tagger)
        doc.tag_ner(self._ner_tagger)

        for span in doc.spans:
            if span.type == "LOC":
                span.normalize(self._morph_vocab)
                canon = normalize_region_canonical(span.normal or span.text)
                if canon:
                    found.setdefault(canon, span.text)

        for match in self._addr_extractor(text):
            val = getattr(match.fact, "value", None)
            if val:
                canon = normalize_region_canonical(str(val))
                if canon:
                    found.setdefault(canon, str(val))

        for match in CYRILLIC_WORD_RE.finditer(text):
            tok = match.group(0)
            low = tok.lower().replace("ё", "е")
            lemma = normalize_token(tok)
            if low in GEO_TOKEN_TO_CANON:
                found.setdefault(GEO_TOKEN_TO_CANON[low], tok)
            elif lemma in GEO_TOKEN_TO_CANON:
                found.setdefault(GEO_TOKEN_TO_CANON[lemma], tok)

        return list(found.items())

    def _extract_dates(self, text: str, reference_date: date) -> list[tuple[date, str]]:
        self._ensure_natasha()
        extracted: dict[date, str] = {}

        for match in self._dates_extractor(text):
            fact = match.fact
            day = getattr(fact, "day", None)
            month = getattr(fact, "month", None)
            year = getattr(fact, "year", None) or reference_date.year
            if day and month:
                try:
                    extracted.setdefault(date(int(year), int(month), int(day)), text[match.start:match.stop])
                except ValueError:
                    pass

        for m in NUMERIC_DATE_RE.finditer(text):
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if y < 100:
                y += 2000
            try:
                extracted.setdefault(date(y, mo, d), m.group(0))
            except ValueError:
                pass

        for m in VERBAL_DATE_RE.finditer(text):
            d = int(m.group(1))
            mo = RUSSIAN_MONTHS[m.group(2).lower()]
            y = int(m.group(3)) if m.group(3) else reference_date.year
            try:
                extracted.setdefault(date(y, mo, d), m.group(0))
            except ValueError:
                pass

        return list(extracted.items())

    def auditAds(self, ads: list[Ad], reference_date: date) -> list[AuditWarning]:
        warnings: list[AuditWarning] = []
        warning_id = 1

        for ad in ads:
            expected_region = normalize_region_canonical(ad.region) if ad.region else None
            reported_expired_dates: set[date] = set()

            for elem_name, elem_text in (("Заголовок", ad.title), ("Текст объявления", ad.bodyText)):
                if expected_region:
                    for canon_city, _ in self._extract_geo_mentions(elem_text):
                        if canon_city != expected_region:
                            warnings.append(
                                AuditWarning(
                                    id=warning_id,
                                    ad_id=ad.id,
                                    warningType="Несоответствие региона",
                                    adElement=elem_name,
                                    description=f"в тексте указан регион «{canon_city.title()}», в настройках группы «{ad.region}».",
                                )
                            )
                            warning_id += 1

                for found_dt, _ in self._extract_dates(elem_text, reference_date):
                    if found_dt < reference_date and found_dt not in reported_expired_dates:
                        reported_expired_dates.add(found_dt)
                        warnings.append(
                            AuditWarning(
                                id=warning_id,
                                ad_id=ad.id,
                                warningType="Просроченная акция",
                                adElement=elem_name,
                                description=f"дата «{found_dt.strftime('%d.%m.%Y')}» в тексте меньше текущей даты.",
                            )
                        )
                        warning_id += 1

            if (
                ad.promoEndDate is not None
                and ad.promoEndDate < reference_date
                and ad.promoEndDate not in reported_expired_dates
            ):
                warnings.append(
                    AuditWarning(
                        id=warning_id,
                        ad_id=ad.id,
                        warningType="Просроченная акция",
                        adElement="Дата окончания акции",
                        description=f"дата окончания акции «{ad.promoEndDate.strftime('%d.%m.%Y')}» истекла.",
                    )
                )
                warning_id += 1

        return warnings

    def pingNode(self) -> int:
        t0 = time.perf_counter()
        try:
            if not self.lemmatizePhrase("проверка"):
                return -1
            return max(1, int((time.perf_counter() - t0) * 1000))
        except Exception:
            return -1