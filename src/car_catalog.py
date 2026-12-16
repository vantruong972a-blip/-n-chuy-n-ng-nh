"""Danh mục dòng xe và phiên bản tham khảo từ năm 2022 trở về trước cho trang định giá.

Kết hợp các dòng xe và phiên bản đã có trong dữ liệu huấn luyện (ưu tiên đứng trước để khớp đúng tên cột
của mô hình đã train) với danh mục tham khảo <= 2022 trong `car_catalog_2022.json`. Không dùng để huấn luyện
hay thay đổi mô hình; hãng không có mẫu xe trước/đến 2022 giữ danh sách dòng xe rỗng.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

CATALOG_PATH = Path(__file__).resolve().parent / "car_catalog_2022.json"
PLACEHOLDER_MODELS = {"other", "khac", "khác"}

_CATALOG_CACHE: Dict[str, dict] = {}
_CLEAN_CACHE: Dict[Tuple[str, float], Tuple[Dict[str, List[str]], Dict[str, Dict[str, List[str]]]]] = {}


def _norm_key(s: str) -> str:
    """Chuẩn hóa về chữ-số ASCII để khử trùng lặp tên gần giống nhau (vd 'cx-5' và 'cx5')."""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", t)


def load_catalog(path: Path = CATALOG_PATH) -> dict:
    key = str(Path(path).resolve())
    if key not in _CATALOG_CACHE:
        _CATALOG_CACHE[key] = json.loads(Path(path).read_text(encoding="utf-8"))
    return _CATALOG_CACHE[key]


def _extract_clean_maps(
    clean_csv: Optional[Path],
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, List[str]]]]:
    """Đọc danh sách (brand -> [model]) và (brand -> model -> [variant]) theo tần suất từ clean.csv."""
    if not clean_csv:
        return {}, {}
    p = Path(clean_csv)
    if not p.is_file():
        return {}, {}
    cache_key = (str(p.resolve()), p.stat().st_mtime)
    if cache_key in _CLEAN_CACHE:
        return _CLEAN_CACHE[cache_key]

    try:
        header = pd.read_csv(p, nrows=0).columns.tolist()
        cols = [c for c in ("brand", "model", "variant") if c in header]
        if "brand" not in cols or "model" not in cols:
            return {}, {}
        df = pd.read_csv(p, usecols=cols, dtype=str, low_memory=False)
    except Exception:
        return {}, {}

    df["brand"] = df["brand"].fillna("").astype(str).str.lower().str.strip()
    df["model"] = df["model"].fillna("").astype(str).str.lower().str.strip()
    df = df[(df["brand"] != "") & (df["model"] != "") & (~df["model"].isin(PLACEHOLDER_MODELS))]

    clean_bm: Dict[str, List[str]] = {}
    for (b, m), _ in df.groupby(["brand", "model"], sort=False).size().sort_values(ascending=False).items():
        clean_bm.setdefault(b, []).append(m)

    clean_var: Dict[str, Dict[str, List[str]]] = {}
    if "variant" in df.columns:
        dv = df[df["variant"].notna()].copy()
        dv["variant"] = dv["variant"].astype(str).str.lower().str.strip()
        dv = dv[(dv["variant"] != "") & (~dv["variant"].isin(PLACEHOLDER_MODELS))]
        for (b, m, v), _ in dv.groupby(["brand", "model", "variant"], sort=False).size().sort_values(ascending=False).items():
            clean_var.setdefault(b, {}).setdefault(m, []).append(v)

    _CLEAN_CACHE.clear()
    _CLEAN_CACHE[cache_key] = (clean_bm, clean_var)
    return clean_bm, clean_var


def _dedup_variants(items: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in items:
        v = " ".join(str(raw).strip().lower().split())
        if not v or len(v) > 60 or v in PLACEHOLDER_MODELS:
            continue
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def build_valuation_catalog(
    ref: dict,
    clean_csv: Optional[Path] = None,
    catalog_path: Path = CATALOG_PATH,
) -> dict:
    """Tạo danh mục {max_year, brand_models, model_variants} cho API /api/meta.

    - Giữ nguyên mọi hãng mà mô hình đang hỗ trợ trong reference_stats.json.
    - Với mỗi hãng không nằm trong `empty_brands`: ghép theo thứ tự ưu tiên
      (1) model trong reference_stats.json -> (2) model trong clean.csv -> (3) model <= 2022 trong catalog JSON.
    - Loại bỏ giá trị đại diện ('other', 'khac', 'khác') khỏi gợi ý dòng xe.
    """
    cat = load_catalog(catalog_path)
    supported_brands = list(((ref.get("categorical") or {}).get("brand") or {}).get("freq", {}).keys())
    empty_brands = {str(b).strip().lower() for b in (cat.get("empty_brands") or [])}
    ref_bm = ref.get("brand_models") or {}
    cat_brands = cat.get("brands") or {}
    clean_bm, clean_var = _extract_clean_maps(clean_csv)

    brand_models: Dict[str, List[str]] = {}
    model_variants: Dict[str, Dict[str, List[str]]] = {}

    for raw_brand in supported_brands:
        brand = str(raw_brand).strip().lower()
        if brand in empty_brands:
            brand_models[brand] = []
            model_variants[brand] = {}
            continue

        cat_models_map = cat_brands.get(brand) or {}
        # Bảng ánh xạ norm_key -> danh sách phiên bản trong catalog để không bỏ sót khi tên trong train viết khác dấu gạch/khoảng trắng
        cat_var_by_norm: Dict[str, List[str]] = {}
        for cm, cvars in cat_models_map.items():
            nk = _norm_key(cm)
            if nk:
                cat_var_by_norm.setdefault(nk, []).extend(cvars or [])

        ordered_models: List[str] = []
        seen_norm = set()
        candidates = (
            list(ref_bm.get(brand, []))
            + list(clean_bm.get(brand, []))
            + list(cat_models_map.keys())
        )
        for raw_m in candidates:
            m = " ".join(str(raw_m).strip().lower().split())
            if not m or len(m) > 60 or m in PLACEHOLDER_MODELS:
                continue
            nk = _norm_key(m)
            if not nk or nk in seen_norm:
                continue
            seen_norm.add(nk)
            ordered_models.append(m)

        brand_models[brand] = ordered_models
        mv: Dict[str, List[str]] = {}
        clean_brand_vars = clean_var.get(brand, {})
        for m in ordered_models:
            raw_vars = list(clean_brand_vars.get(m, []))
            raw_vars.extend(cat_models_map.get(m, []))
            raw_vars.extend(cat_var_by_norm.get(_norm_key(m), []))
            vars_clean = _dedup_variants(raw_vars)
            if vars_clean:
                mv[m] = vars_clean
        model_variants[brand] = mv

    return {
        "max_year": int(cat.get("max_year", 2022)),
        "brand_models": brand_models,
        "model_variants": model_variants,
    }
