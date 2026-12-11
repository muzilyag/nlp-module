from __future__ import annotations

import re
from pathlib import Path

import openpyxl
import pandas as pd
import xlrd

from app.nlp.text_ops import clean_cell_text, lemmatize_phrase, yandex_char_len

SNIPPET_MARKER = "контента поискового сниппета"
MINUS_TOKEN_RE = re.compile(r"(?:^|\s)-([а-яёa-z0-9!]+)", flags=re.IGNORECASE)
SERVICE_ROW_PREFIXES = ("Клиент:", "Отчет:", "Период:", "Итого")
HEADER_CELLS = frozenset({
    "ключевые слова", "ключи", "ключ", "фраза", "ключевая фраза",
    "группа", "группы", "название группы",
})


def _extract_region(campaign: str) -> str:
    parts = [p.strip() for p in campaign.split("|") if p.strip()]
    return parts[-1] if parts else ""


def _read_tabular(path: Path) -> list[tuple[str, pd.DataFrame]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return [(path.stem, pd.read_csv(path, sep=None, engine="python"))]
    if suffix in {".xlsx", ".xls"}:
        xls = pd.ExcelFile(path)
        return [(sh, pd.read_excel(xls, sheet_name=sh)) for sh in xls.sheet_names]
    raise ValueError(f"Unsupported file format: {suffix}")


def parse_ads_file(path: str | Path, enforce_limits: bool = True) -> pd.DataFrame:
    frames = [df.assign(source_sheet=name) for name, df in _read_tabular(Path(path))]
    df = pd.concat(frames, ignore_index=True)
    col_map = {
        "Название кампании": "campaign",
        "Название группы": "group_name",
        "Ключевая фраза": "keyword",
        "Тип условия показа": "targeting_type",
        "Заголовок": "title",
        "Текст": "body_text",
        "CTR, %": "ctr",
        "Конверсии": "conversions",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    for col in ("title", "body_text", "keyword", "group_name", "campaign", "promo_end_date"):
        df[col] = df[col].map(clean_cell_text) if col in df.columns else ""
    df["region"] = df["region"].map(clean_cell_text) if "region" in df.columns else df["campaign"].map(_extract_region)

    valid_mask = (
        (df["title"] != "")
        & (df["body_text"] != "")
        & (~df["title"].str.lower().str.contains(SNIPPET_MARKER, regex=False))
        & (~df["body_text"].str.lower().str.contains(SNIPPET_MARKER, regex=False))
    )
    if enforce_limits:
        valid_mask = valid_mask & (df["title"].map(yandex_char_len) <= 56) & (df["body_text"].map(yandex_char_len) <= 81)

    df = df.loc[valid_mask].copy()
    df["context_phrase"] = df["keyword"].where(df["keyword"] != "", df["group_name"])
    if "conversions" in df.columns:
        df["conversions"] = pd.to_numeric(df["conversions"], errors="coerce").fillna(0)
        df = df.sort_values("conversions", ascending=False)
    dedup_key = (
        df["context_phrase"].map(lemmatize_phrase)
        + "||"
        + df["title"].str.lower()
        + "||"
        + df["body_text"].str.lower()
    )
    return df.loc[~dedup_key.duplicated()].reset_index(drop=True)


def _parse_xls_color_blocks(path: Path) -> pd.DataFrame:
    wb = xlrd.open_workbook(str(path), formatting_info=True)
    sh = wb.sheet_by_index(0)
    domain = path.stem.lower()
    first_val = clean_cell_text(sh.cell_value(0, 0)).lower() if sh.nrows > 0 else ""
    start_row = 1 if first_val in HEADER_CELLS else 0
    rows: list[dict[str, str]] = []
    cluster_idx = 0
    prev_bg = None
    for r in range(start_row, sh.nrows):
        phrase = clean_cell_text(sh.cell_value(r, 0))
        if not phrase:
            continue
        bg = wb.xf_list[sh.cell_xf_index(r, 0)].background.pattern_colour_index
        if bg != prev_bg:
            cluster_idx += 1
            prev_bg = bg
        rows.append({"domain": domain, "cluster": f"{domain}::c{cluster_idx}", "phrase": phrase})
    return pd.DataFrame(rows)


def parse_clusters_file(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    domain = p.stem.lower()
    if suffix == ".xls":
        wb = xlrd.open_workbook(str(p), formatting_info=True)
        sh = wb.sheet_by_index(0)
        col1_filled = sum(1 for r in range(sh.nrows) if sh.ncols > 1 and clean_cell_text(sh.cell_value(r, 1)))
        if col1_filled < 2:
            df = _parse_xls_color_blocks(p)
        else:
            raw = pd.read_excel(p).iloc[:, :2].copy()
            raw.columns = ["cluster", "phrase"]
            raw["cluster"] = domain + "::" + raw["cluster"].ffill().map(clean_cell_text)
            raw["domain"] = domain
            df = raw
    elif suffix in {".xlsx", ".csv"}:
        raw = pd.read_csv(p, sep=None, engine="python") if suffix == ".csv" else pd.read_excel(p)
        df = raw.iloc[:, :2].copy()
        df.columns = ["cluster", "phrase"]
        df["cluster"] = domain + "::" + df["cluster"].ffill().map(clean_cell_text)
        df["domain"] = domain
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    df["phrase"] = df["phrase"].map(clean_cell_text)
    df = df[(df["cluster"] != f"{domain}::") & (df["phrase"] != "")].copy()
    dedup_key = df["cluster"] + "||" + df["phrase"].map(lemmatize_phrase)
    return df.loc[~dedup_key.duplicated(), ["domain", "cluster", "phrase"]].reset_index(drop=True)


def parse_search_queries_file(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    p = Path(path)
    suffix = p.suffix.lower()
    red_queries: set[str] = set()
    if suffix == ".xlsx":
        wb = openpyxl.load_workbook(p, data_only=True)
        ws = wb.active
        header_row = 1
        for r in range(1, min(15, ws.max_row + 1)):
            vals = [clean_cell_text(ws.cell(r, c).value) for c in range(1, ws.max_column + 1)]
            if "Поисковый запрос" in vals:
                header_row = r
                break
        headers = [clean_cell_text(ws.cell(header_row, c).value) for c in range(1, ws.max_column + 1)]
        q_col = headers.index("Поисковый запрос") + 1
        records: list[dict[str, object]] = []
        for r in range(header_row + 1, ws.max_row + 1):
            row_vals = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
            first = clean_cell_text(row_vals[0])
            if not first or first.startswith(SERVICE_ROW_PREFIXES):
                continue
            cell = ws.cell(r, q_col)
            is_red = bool(
                cell.font
                and cell.font.color
                and cell.font.color.type == "rgb"
                and cell.font.color.rgb == "FFFF0000"
            )
            q_text = clean_cell_text(row_vals[q_col - 1])
            if is_red and q_text:
                red_queries.add(q_text.lower())
            rec = dict(zip(headers, row_vals))
            rec["is_manual_minus"] = is_red
            records.append(rec)
        df = pd.DataFrame(records)
    elif suffix == ".csv":
        df = pd.read_csv(p, sep=None, engine="python")
        df["is_manual_minus"] = False
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    col_map = {
        "Поисковый запрос": "query",
        "Категория запроса": "category",
        "Название кампании": "campaign",
        "Название группы": "group_name",
        "Ключевая фраза": "keyword",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    for col in ("query", "category", "campaign", "group_name", "keyword"):
        df[col] = df[col].map(clean_cell_text) if col in df.columns else ""
    embedded_minus = sorted({
        m.lower().lstrip("!")
        for kw in df["keyword"]
        if kw
        for m in MINUS_TOKEN_RE.findall(kw)
    })
    df = df[df["query"] != ""].copy()
    q_lower = df["query"].str.lower()
    df["is_manual_minus"] = df["is_manual_minus"] | q_lower.isin(red_queries)
    dedup_key = q_lower + "||" + df["group_name"].str.lower()
    return df.loc[~dedup_key.duplicated()].reset_index(drop=True), embedded_minus