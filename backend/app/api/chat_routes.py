from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.api.auth_routes import get_current_user
from app.config import settings
from app.db.models import ChatMessageORM, ChatSessionORM, UserORM, get_db
from app.nlp.engine import NlpSemanticsEngine
from app.nlp.entities import Ad, Keyword
from app.nlp.io_parsers import parse_ads_file, parse_clusters_file, parse_search_queries_file
from app.nlp.neural_ad_gen import NeuralAdGenerator
from app.nlp.neural_enhancers import (
    NeuralSpellChecker,
    NliContextFilter,
    strip_geo_tokens,
)
from app.nlp.text_ops import clean_cell_text, lemmatize_phrase

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

engine = NlpSemanticsEngine(
    clusterThreshold=settings.cluster_threshold,
    embeddingModelPath=settings.embedding_model_path,
)
neural_gen = NeuralAdGenerator(
    generator_model_path=settings.generator_model_path,
    embedding_model_path=settings.embedding_model_path,
)
nli_filter = NliContextFilter(
    nli_model_path=settings.nli_model_path,
    embedding_model_path=settings.embedding_model_path,
)
neural_spellchecker = NeuralSpellChecker(
    model_path=settings.spellcheck_model_path,
)

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/models_artifacts"))
CONFLICT_ID_RE = re.compile(r"ID=(\d+)")
MINUS_QUOTE_RE = re.compile(r"«([^»]+)»")
INLINE_MINUS_RE = re.compile(
    r'(?:^|(?<=[\s,;]))-(?:"([^"]+)"|«([^»]+)»|([а-яёa-z][а-яёa-z0-9/-]*))',
    flags=re.IGNORECASE,
)


class RenameSessionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=160)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def _read_upload_limited(upload: UploadFile) -> bytes:
    limit = settings.max_upload_bytes
    data = await upload.read(limit + 1)
    if len(data) > limit:
        max_mb = max(1, limit // (1024 * 1024))
        raise HTTPException(status_code=413, detail=f"Файл превышает допустимый размер ({max_mb} МБ)")
    return data


def _parse_iso_date(raw: Optional[str]) -> Optional[date]:
    if not raw or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _serialize_message(msg: ChatMessageORM) -> dict[str, Any]:
    return {
        "id": msg.id,
        "role": msg.role,
        "taskType": msg.task_type,
        "content": msg.content,
        "attachmentName": msg.attachment_name,
        "payload": msg.payload_json,
        "createdAt": msg.created_at.isoformat(),
    }


def _build_summary_badge(sess: ChatSessionORM) -> tuple[str, str]:
    assistant_msgs = [m for m in sess.messages if m.role == "assistant" and m.payload_json]
    if not assistant_msgs:
        return "semantics", ""
    last = assistant_msgs[-1]
    p = last.payload_json or {}
    if last.task_type == "semantics":
        total_kw = len(p.get("keywords", []))
        n_cl = (p.get("metrics") or {}).get("n_clusters", 0)
        return "semantics", f"{total_kw} фр · {n_cl} кл"
    total_ads = p.get("processedCount", 0)
    err_ads = p.get("adsWithErrors", 0)
    return "audit", f"{total_ads} объявл · {err_ads} ош"


def _serialize_session_summary(sess: ChatSessionORM) -> dict[str, Any]:
    ctx = sess.context_json or {}
    last_task_type, summary_badge = _build_summary_badge(sess)
    return {
        "id": sess.id,
        "title": sess.title,
        "taskType": last_task_type,
        "summaryBadge": summary_badge,
        "messageCount": len(sess.messages),
        "keywordsInContext": len(ctx.get("keywords", [])),
        "adsInContext": len(ctx.get("ads", [])),
        "createdAt": sess.created_at.isoformat(),
        "updatedAt": sess.updated_at.isoformat(),
    }


def _serialize_session_detail(sess: ChatSessionORM) -> dict[str, Any]:
    ctx = sess.context_json or {}
    return {
        **_serialize_session_summary(sess),
        "businessContext": str(ctx.get("business_context") or ""),
        "ignoreGeo": bool(ctx.get("ignore_geo", False)),
        "messages": [_serialize_message(m) for m in sess.messages],
    }


def _get_user_session(db: Session, user_id: int, session_id: int) -> ChatSessionORM:
    sess = (
        db.query(ChatSessionORM)
        .filter(ChatSessionORM.id == session_id, ChatSessionORM.user_id == user_id)
        .first()
    )
    if sess is None:
        raise HTTPException(status_code=404, detail="Запуск не найден")
    return sess


def _build_pca_points(
    cluster_res: dict[str, Any],
    orig_phrases: dict[int, str],
) -> tuple[list[dict[str, Any]], list[float]]:
    embeddings: np.ndarray = cluster_res["embeddings"]
    kws: list[Keyword] = cluster_res["clustered_keywords"]
    clusters: dict[int, dict[str, Any]] = cluster_res["clusters"]
    n = embeddings.shape[0]
    if n == 0:
        return [], [0.0, 0.0]
    if n == 1:
        kw = kws[0]
        return [{
            "id": kw.id,
            "phrase": orig_phrases.get(kw.id, kw.phrase),
            "clusterId": kw.clusterGroupId,
            "x": 0.0,
            "y": 0.0,
            "isCentroid": True,
            "isMinusCandidate": kw.isMinusCandidate,
        }], [100.0, 0.0]

    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)
    var_ratio = [round(float(v * 100.0), 1) for v in pca.explained_variance_ratio_]
    centroid_phrases = {cid: info["centroid_phrase"] for cid, info in clusters.items()}

    points: list[dict[str, Any]] = []
    for kw, xy in zip(kws, coords):
        is_centroid = (kw.clean_phrase or kw.phrase) == centroid_phrases.get(kw.clusterGroupId)
        points.append({
            "id": kw.id,
            "phrase": orig_phrases.get(kw.id, kw.phrase),
            "clusterId": kw.clusterGroupId,
            "x": round(float(xy[0]), 4),
            "y": round(float(xy[1]), 4),
            "isCentroid": is_centroid,
            "isMinusCandidate": kw.isMinusCandidate,
        })
    return points, var_ratio


def _extract_keywords_from_file(path: Path, max_rows: Optional[int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = pd.read_csv(path, sep=None, engine="python")
        cols_lower = {c.lower().strip(): c for c in df.columns}
        if "phrase" in cols_lower:
            p_col = cols_lower["phrase"]
            m_col = cols_lower.get("is_minus")
            g_col = cols_lower.get("adgroup_id")
            for row in df.iloc[:max_rows].itertuples(index=False):
                row_d = dict(zip(df.columns, row))
                phrase = clean_cell_text(row_d[p_col])
                if not phrase:
                    continue
                is_m = str(row_d.get(m_col, "0")).strip().lower() in {"1", "true"} if m_col else phrase.startswith("-")
                gid = int(row_d[g_col]) if g_col and str(row_d[g_col]).isdigit() else 1
                rows.append({"phrase": phrase, "is_minus": is_m, "adgroup_id": gid})
            if rows:
                return rows

    try:
        q_df, embedded_minus = parse_search_queries_file(path)
        if "query" in q_df.columns and len(q_df) > 0:
            for row in q_df.iloc[:max_rows].itertuples(index=False):
                rows.append({
                    "phrase": str(row.query),
                    "is_minus": bool(row.is_manual_minus),
                    "adgroup_id": 1,
                })
            for tok in embedded_minus:
                rows.append({"phrase": f"-{tok}", "is_minus": True, "adgroup_id": 1})
            return rows
    except Exception:
        pass

    cl_df = parse_clusters_file(path)
    for phrase in cl_df["phrase"].iloc[:max_rows].tolist():
        rows.append({"phrase": phrase, "is_minus": phrase.startswith("-"), "adgroup_id": 1})
    return rows


def _extract_inline_minus_words(raw_text: str) -> tuple[str, list[str]]:
    minus_items: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        val = (match.group(1) or match.group(2) or match.group(3) or "").strip()
        if val:
            minus_items.append(f"-{val}")
        return ""

    cleaned = INLINE_MINUS_RE.sub(_collect, raw_text)
    cleaned = re.sub(r"(?:^|(?<=\s))[,;]+", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip(" \t\r\n,;")
    return cleaned, minus_items


def _run_semantics_pipeline(
    kw_records: list[dict[str, Any]],
    threshold: float,
    auto_threshold: bool,
    source_name: str,
    business_context: str = "",
    ignore_geo: bool = False,
) -> tuple[str, dict[str, Any]]:
    kw_entities = [
        Keyword(
            id=idx,
            adgroup_id=int(rec.get("adgroup_id", 1)),
            phrase=str(rec["phrase"]),
            is_minus=bool(rec.get("is_minus", False)),
        )
        for idx, rec in enumerate(kw_records, start=1)
    ]

    orig_phrases = {kw.id: kw.phrase for kw in kw_entities}
    if ignore_geo:
        for kw in kw_entities:
            if not kw.is_minus:
                kw.phrase = strip_geo_tokens(kw.phrase)

    cluster_res = engine.clusterKeywords(
        kw_entities,
        dedup_clones=True,
        threshold=threshold,
        auto_threshold=auto_threshold,
    )

    pca_points, pca_variance = _build_pca_points(cluster_res, orig_phrases)

    if ignore_geo:
        centroid_orig: dict[int, str] = {}
        for kw in cluster_res["clustered_keywords"]:
            c_info = cluster_res["clusters"].get(kw.clusterGroupId)
            if c_info and (kw.clean_phrase or kw.phrase) == c_info["centroid_phrase"]:
                centroid_orig[kw.clusterGroupId] = orig_phrases[kw.id]
        for cid, orig_c in centroid_orig.items():
            cluster_res["clusters"][cid]["centroid_phrase"] = orig_c
        for kw in kw_entities:
            kw.phrase = orig_phrases[kw.id]
            kw.lemma = lemmatize_phrase(kw.phrase)

    has_business_ctx = bool(business_context.strip())
    recs = engine.findMinusWordConflicts(
        kw_entities,
        use_cluster_outlier_heuristic=not has_business_ctx,
        cluster_result=cluster_res,
    )

    conflict_target_by_phrase: dict[str, int] = {}
    conflicts_out: list[dict[str, Any]] = []
    for rec in recs:
        parts = rec.proposedAction.split("||", 1)
        problem = parts[0]
        action = parts[1] if len(parts) > 1 else parts[0]
        conflicts_out.append({
            "id": rec.id,
            "adgroupId": rec.adgroup_id,
            "recType": rec.recType,
            "problem": problem,
            "action": action,
        })
        if rec.recType == "Конфликт минус-слова":
            m_phrase = MINUS_QUOTE_RE.search(problem)
            m_id = CONFLICT_ID_RE.search(problem)
            if m_phrase:
                conflict_target_by_phrase[m_phrase.group(1)] = int(m_id.group(1)) if m_id else 1

    if has_business_ctx:
        nli_recs = nli_filter.find_minus_candidates(
            business_context=business_context,
            kw_entities=kw_entities,
            embeddings=cluster_res["embeddings"],
            clustered_keywords=cluster_res["clustered_keywords"],
            engine_obj=engine,
            start_rec_id=len(conflicts_out) + 1,
        )
        conflicts_out.extend(nli_recs)

    cand_ids = {kw.id for kw in kw_entities if kw.isMinusCandidate}
    for pt in pca_points:
        if pt["id"] in cand_ids:
            pt["isMinusCandidate"] = True

    keywords_out: list[dict[str, Any]] = []
    for kw in kw_entities:
        has_conflict = kw.is_minus and kw.phrase in conflict_target_by_phrase
        if has_conflict:
            label = f"Минус-слово (Конфликт с ID {conflict_target_by_phrase[kw.phrase]})"
        elif kw.is_minus:
            label = "Минус-слово"
        elif kw.isMinusCandidate:
            label = "Кандидат в минус-слова"
        else:
            label = "Ключевая фраза"
        keywords_out.append({
            "id": kw.id,
            "adgroupId": kw.adgroup_id,
            "phrase": kw.phrase,
            "lemma": kw.lemma,
            "clusterId": kw.clusterGroupId,
            "isMinus": kw.is_minus,
            "isMinusCandidate": kw.isMinusCandidate,
            "hasConflict": has_conflict,
            "label": label,
        })

    clusters_out = [
        {
            "clusterId": cid,
            "centroidPhrase": info["centroid_phrase"],
            "size": info["size"],
            "meanCohesion": info["mean_cohesion"],
        }
        for cid, info in cluster_res["clusters"].items()
    ]

    target_clusters = {
        cid: info for cid, info in cluster_res["clusters"].items() if info["size"] >= 2
    } or cluster_res["clusters"]
    drafts = neural_gen.generate_for_clusters(
        target_clusters,
        embedder=engine._ensure_embedder(),
    )
    rec_counts = dict(Counter(r["recType"] for r in conflicts_out))

    m = cluster_res["metrics"]
    sil_text = f", Silhouette {m['silhouette']}" if m["silhouette"] is not None else ""
    summary = (
        f"Обработано фраз: {len(kw_entities)} ({source_name}). "
        f"Кластеров: {m['n_clusters']} (порог {m['threshold']}{sil_text}), "
        f"конфликтов/кандидатов: {len(conflicts_out)}, объявлений: {len(drafts)}."
    )

    payload = {
        "kind": "semantics",
        "sourceName": source_name,
        "modelName": Path(engine.embeddingModelPath).name,
        "metrics": m,
        "optimalThreshold": cluster_res["optimal_threshold"],
        "removedClonesCount": cluster_res["removed_clones_count"],
        "thresholdSweep": cluster_res["threshold_sweep"],
        "clusters": clusters_out,
        "keywords": keywords_out,
        "conflicts": conflicts_out,
        "conflictsByType": rec_counts,
        "drafts": drafts,
        "pcaPoints": pca_points,
        "pcaVariance": pca_variance,
    }
    return summary, payload


def _run_audit_pipeline(
    ad_records: list[dict[str, Any]],
    ref_date: date,
    source_name: str,
    business_context: str = "",
) -> tuple[str, dict[str, Any]]:
    ad_entities = [
        Ad(
            id=idx,
            adgroup_id=1,
            region=str(rec.get("region") or "").strip(),
            title=str(rec.get("title") or ""),
            bodyText=str(rec.get("bodyText") or ""),
            promoEndDate=_parse_iso_date(rec.get("promoEndDate")),
        )
        for idx, rec in enumerate(ad_records, start=1)
    ]

    engine_warnings = engine.auditAds(ad_entities, reference_date=ref_date)

    ads_out = [
        {
            "id": ent.id,
            "group": str(rec.get("group") or "Объявления"),
            "region": ent.region,
            "title": ent.title,
            "bodyText": ent.bodyText,
            "promoEndDate": ent.promoEndDate.isoformat() if ent.promoEndDate else None,
            "warnings": [],
        }
        for ent, rec in zip(ad_entities, ad_records)
    ]

    merged_warnings: list[dict[str, Any]] = [
        {
            "adId": w.ad_id,
            "warningType": w.warningType,
            "adElement": w.adElement,
            "description": w.description,
        }
        for w in engine_warnings
    ]

    spell_warnings = neural_spellchecker.check_ads(ads_out, business_context=business_context)
    merged_warnings.extend(spell_warnings)

    warnings_flat: list[dict[str, Any]] = []
    by_ad: dict[int, list[dict[str, Any]]] = {a["id"]: [] for a in ads_out}
    for idx, w in enumerate(merged_warnings, start=1):
        item = {"id": idx, **w}
        warnings_flat.append(item)
        by_ad.setdefault(item["adId"], []).append(item)

    for ad in ads_out:
        ad["warnings"] = by_ad.get(ad["id"], [])

    summary_by_type = dict(Counter(w["warningType"] for w in warnings_flat))
    ads_with_err = sum(1 for a in ads_out if len(a["warnings"]) > 0)

    summary = (
        f"Проверено объявлений: {len(ads_out)} ({source_name}, дата {ref_date.isoformat()}). "
        f"С ошибками: {ads_with_err}, всего замечаний: {len(warnings_flat)}."
    )
    payload = {
        "kind": "audit",
        "sourceName": source_name,
        "referenceDate": ref_date.isoformat(),
        "processedCount": len(ads_out),
        "adsWithErrors": ads_with_err,
        "totalWarnings": len(warnings_flat),
        "summaryByType": summary_by_type,
        "ads": ads_out,
        "warnings": warnings_flat,
    }
    return summary, payload


@router.get("/status")
def get_status(_: UserORM = Depends(get_current_user)) -> dict[str, Any]:
    ping_ms = engine.pingNode()
    training_report = None
    generator_report = None

    rp = ARTIFACTS_DIR / "training_report.json"
    if rp.is_file():
        try:
            training_report = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            pass

    gp = ARTIFACTS_DIR / "generator_report.json"
    if gp.is_file():
        try:
            generator_report = json.loads(gp.read_text(encoding="utf-8"))
        except Exception:
            pass

    return {
        "ok": ping_ms > 0,
        "pingMs": ping_ms,
        "modelName": Path(engine.embeddingModelPath).name,
        "generatorModelName": neural_gen.model_short_name,
        "nliModelName": nli_filter.model_short_name,
        "spellcheckModelName": neural_spellchecker.model_short_name,
        "trainingReport": training_report,
        "generatorReport": generator_report,
    }


@router.get("/sessions")
def list_sessions(
    current_user: UserORM = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    sessions = (
        db.query(ChatSessionORM)
        .filter(ChatSessionORM.user_id == current_user.id)
        .order_by(ChatSessionORM.updated_at.desc(), ChatSessionORM.id.desc())
        .all()
    )
    return [_serialize_session_summary(s) for s in sessions if len(s.messages) > 0]


@router.post("/sessions")
def create_session(
    current_user: UserORM = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    sess = ChatSessionORM(user_id=current_user.id, title="Новый анализ", context_json={})
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return _serialize_session_detail(sess)


@router.get("/sessions/{session_id}")
def get_session(
    session_id: int,
    current_user: UserORM = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    sess = _get_user_session(db, current_user.id, session_id)
    return _serialize_session_detail(sess)


@router.patch("/sessions/{session_id}")
def rename_session(
    session_id: int,
    payload: RenameSessionRequest,
    current_user: UserORM = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    sess = _get_user_session(db, current_user.id, session_id)
    sess.title = payload.title.strip()
    sess.updated_at = _utcnow()
    db.commit()
    db.refresh(sess)
    return _serialize_session_summary(sess)


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: int,
    current_user: UserORM = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, bool]:
    sess = _get_user_session(db, current_user.id, session_id)
    db.delete(sess)
    db.commit()
    return {"ok": True}


@router.post("/sessions/{session_id}/messages")
async def send_message(
    session_id: int,
    taskType: str = Form("semantics"),
    businessContext: str = Form(""),
    ignoreGeo: bool = Form(False),
    threshold: float = Form(0.75),
    autoThreshold: bool = Form(False),
    maxRows: int = Form(0),
    referenceDate: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    current_user: UserORM = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    sess = _get_user_session(db, current_user.id, session_id)
    ctx = dict(sess.context_json or {})
    clean_biz = businessContext.strip()
    attachment_name: Optional[str] = file.filename if file and file.filename else None
    clamped_rows: Optional[int] = None if maxRows <= 0 else max(10, maxRows)

    if taskType == "semantics":
        existing_kws: list[dict[str, Any]] = list(ctx.get("keywords", []))
        source_name = str(ctx.get("keywords_source") or "Файл")

        if file is not None and file.filename:
            suffix = Path(file.filename).suffix.lower()
            if suffix not in {".xlsx", ".xls", ".csv"}:
                raise HTTPException(status_code=400, detail="Поддерживаются форматы .xlsx, .xls, .csv")
            raw_bytes = await _read_upload_limited(file)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)
            try:
                kw_records = _extract_keywords_from_file(tmp_path, max_rows=clamped_rows)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Ошибка чтения файла: {exc}") from exc
            finally:
                tmp_path.unlink(missing_ok=True)
            source_name = file.filename
            user_display = f"Файл: {file.filename}"
        elif existing_kws:
            kw_records = list(existing_kws)
            user_display = "Пересчёт (авто-порог)" if autoThreshold else f"Пересчёт (порог {threshold:.2f})"
        else:
            raise HTTPException(status_code=400, detail="Загрузите файл (.xlsx, .xls, .csv)")

        if not kw_records:
            raise HTTPException(status_code=400, detail="В файле не найдено ключевых фраз")

        nli_context, inline_minus = _extract_inline_minus_words(clean_biz)
        run_kw_records = list(kw_records)
        if inline_minus:
            group_ids = sorted({int(r.get("adgroup_id", 1)) for r in run_kw_records if not r.get("is_minus", False)}) or [1]
            seen = {(r["phrase"].lower(), bool(r["is_minus"]), int(r.get("adgroup_id", 1))) for r in run_kw_records}
            for phrase in inline_minus:
                for gid in group_ids:
                    key = (phrase.lower(), True, gid)
                    if key not in seen:
                        run_kw_records.append({"phrase": phrase, "is_minus": True, "adgroup_id": gid})
                        seen.add(key)

        summary_text, payload = await run_in_threadpool(
            _run_semantics_pipeline,
            run_kw_records,
            max(0.5, min(threshold, 0.95)),
            autoThreshold,
            source_name,
            nli_context,
            ignoreGeo,
        )
        ctx["keywords"] = kw_records
        ctx["keywords_source"] = source_name
        ctx["business_context"] = clean_biz
        ctx["ignore_geo"] = ignoreGeo

        if sess.title in {"Новый анализ", "Новый чат"}:
            sess.title = (attachment_name or kw_records[0]["phrase"])[:60]

    elif taskType == "audit":
        existing_ads: list[dict[str, Any]] = list(ctx.get("ads", []))
        source_name = str(ctx.get("ads_source") or "Файл")
        ref_dt = _parse_iso_date(referenceDate) or date.today()

        if file is not None and file.filename:
            suffix = Path(file.filename).suffix.lower()
            if suffix not in {".xlsx", ".xls", ".csv"}:
                raise HTTPException(status_code=400, detail="Поддерживаются форматы .xlsx, .xls, .csv")
            raw_bytes = await _read_upload_limited(file)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)
            try:
                df = parse_ads_file(tmp_path, enforce_limits=False).iloc[:clamped_rows]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Ошибка чтения файла объявлений: {exc}") from exc
            finally:
                tmp_path.unlink(missing_ok=True)

            ad_records = [
                {
                    "group": str(getattr(r, "group_name", "") or "Импорт")[:120],
                    "region": str(getattr(r, "region", "") or "").strip()[:64],
                    "title": str(getattr(r, "title", "")),
                    "bodyText": str(getattr(r, "body_text", "")),
                    "promoEndDate": str(getattr(r, "promo_end_date", "") or "") or None,
                }
                for r in df.itertuples(index=False)
            ]
            source_name = file.filename
            user_display = f"Файл: {file.filename}"
        elif existing_ads:
            ad_records = list(existing_ads)
            user_display = f"Перепроверка (дата {ref_dt.isoformat()})"
        else:
            raise HTTPException(status_code=400, detail="Загрузите файл объявлений (.xlsx, .xls, .csv)")

        if not ad_records:
            raise HTTPException(status_code=400, detail="В файле не найдено объявлений для проверки")

        summary_text, payload = await run_in_threadpool(
            _run_audit_pipeline,
            ad_records,
            ref_dt,
            source_name,
            clean_biz,
        )
        ctx["ads"] = ad_records
        ctx["ads_source"] = source_name
        ctx["business_context"] = clean_biz

        if sess.title in {"Новый анализ", "Новый чат"}:
            sess.title = (attachment_name or f"Аудит: {ad_records[0]['title']}")[:60]
    else:
        raise HTTPException(status_code=400, detail=f"Неизвестный режим: {taskType}")

    user_msg = ChatMessageORM(
        session_id=sess.id,
        role="user",
        task_type=taskType,
        content=user_display,
        attachment_name=attachment_name,
        payload_json=None,
    )
    bot_msg = ChatMessageORM(
        session_id=sess.id,
        role="assistant",
        task_type=taskType,
        content=summary_text,
        attachment_name=None,
        payload_json=payload,
    )
    sess.context_json = ctx
    sess.updated_at = _utcnow()
    db.add_all([user_msg, bot_msg])
    db.commit()
    db.refresh(sess)
    return _serialize_session_detail(sess)