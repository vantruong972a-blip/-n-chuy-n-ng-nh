"""Thu thập dữ liệu mới hợp lệ (API/CSV mở + phản hồi & đóng góp người dùng) và cổng kiểm định.

Nguyên tắc:
- Không sửa Data/raw/. Mọi dữ liệu mới được lưu thành snapshot bất biến tại Data/ingested/*.csv kèm SHA-256 trong manifest.json.
- Không vượt CAPTCHA / anti-bot; chỉ chấp nhận URL HTTPS từ API/nguồn mở được cấu hình và dữ liệu người dùng gửi qua API.
- Kiểm tra lược đồ, phạm vi năm/giá/số chỗ và khử trùng lặp (idempotent) trước khi lưu.
"""
import hashlib
import io
import json
import os
import re
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

import config as C
import data_sources

USER_AGENT = "MLOps-CarPrice-Ingest/1.0"
MANIFEST_FILE = "manifest.json"
SOURCES_FILE = "sources.json"
REPORT_FILE = "last_ingest_report.json"
SNAPSHOT_COLS = list(data_sources.CANON_COLS) + ["ingested_at"]

_CANON_BODY = {"sedan", "suv_crossover", "hatchback", "pickup", "van", "mpv", "coupe", "convertible", "other"}
_CANON_TRANS = {"automatic", "manual", "semi_automatic"}
_CANON_FUEL = {"gasoline", "diesel", "hybrid", "electric"}
_CANON_DRIVE = {"fwd", "rwd", "awd", "4wd"}
_CANON_ORIGIN = {"domestic", "imported"}
_PROVINCE_SET = set(data_sources.PROVINCES)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug_source(name: str) -> str:
    t = unicodedata.normalize("NFKD", str(name or "external")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", "_", t).strip("_")
    return s or "external"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def load_manifest(ingested_dir: Path) -> Dict[str, Any]:
    path = ingested_dir / MANIFEST_FILE
    if not path.exists():
        return {"snapshots": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("snapshots"), list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {"snapshots": []}


def save_manifest(ingested_dir: Path, data: Dict[str, Any]) -> None:
    ingested_dir.mkdir(parents=True, exist_ok=True)
    (ingested_dir / MANIFEST_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def existing_keys(ingested_dir: Path) -> Set[Tuple[str, str]]:
    """Tập khóa (source, source_id) đã có trong các snapshot CSV để đảm bảo ingest lặp lại không tạo bản trùng."""
    keys: Set[Tuple[str, str]] = set()
    if not ingested_dir.is_dir():
        return keys
    for p in sorted(ingested_dir.glob("*.csv")):
        if not p.is_file() or p.stat().st_size <= 0:
            continue
        try:
            df = pd.read_csv(p, usecols=["source", "source_id"], dtype=str, low_memory=False)
        except (ValueError, OSError):
            continue
        for src, sid in zip(df["source"].fillna(""), df["source_id"].fillna("")):
            if src and sid:
                keys.add((src.strip(), sid.strip()))
    return keys


def _norm_cat(val: Any, canon: Set[str], *maps: Dict[str, str]):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = unicodedata.normalize("NFC", str(val)).strip().lower()
    if not s or s in ("nan", "none"):
        return np.nan
    if s in canon:
        return s
    for m in maps:
        if s in m:
            return m[s]
    return np.nan


def _norm_province(val: Any):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none"):
        return np.nan
    slug = s.lower().replace(" ", "-")
    if slug in _PROVINCE_SET:
        return slug
    return data_sources.province_from_address(s)


def _norm_price(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return np.nan
    if isinstance(val, (int, float, np.integer, np.floating)):
        x = float(val)
        return x if np.isfinite(x) else np.nan
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none"):
        return np.nan
    try:
        x = float(s.replace(",", ""))
        return x if np.isfinite(x) else np.nan
    except ValueError:
        return data_sources.parse_vnd_price(s)


def _det_id(row: Dict[str, Any]) -> str:
    payload = "|".join("" if pd.isna(row.get(k)) else str(row.get(k)) for k in ("brand", "model", "year", "mileage_km", "price", "province"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def normalize_records(
    df: pd.DataFrame,
    source_name: str,
    column_map: Optional[Dict[str, str]] = None,
    ingested_at: Optional[str] = None,
) -> pd.DataFrame:
    """Chuẩn hóa bảng đầu vào (API/CSV/log) về đúng CANON_COLS + ingested_at."""
    if df is None or df.empty:
        return pd.DataFrame(columns=SNAPSHOT_COLS)
    work = df.copy()
    if column_map:
        work = work.rename(columns=column_map)
    src = _slug_source(source_name)
    ts = ingested_at or _utc_now()

    def col(name: str) -> pd.Series:
        return work[name] if name in work.columns else pd.Series([np.nan] * len(work), index=work.index)

    out = pd.DataFrame({
        "source": src,
        "source_id": col("source_id").astype(object),
        "brand": col("brand").map(data_sources.norm_brand),
        "model": col("model").map(data_sources.norm_model),
        "variant": col("variant").map(data_sources.norm_text),
        "body_type": col("body_type").map(lambda v: _norm_cat(v, _CANON_BODY, data_sources._BODY, data_sources._BODY_VI)),
        "year": pd.to_numeric(col("year"), errors="coerce"),
        "mileage_km": pd.to_numeric(col("mileage_km"), errors="coerce"),
        "engine_capacity": pd.to_numeric(col("engine_capacity"), errors="coerce"),
        "transmission": col("transmission").map(lambda v: _norm_cat(v, _CANON_TRANS, data_sources._TRANS, data_sources._TRANS_VI)),
        "fuel_type": col("fuel_type").map(lambda v: _norm_cat(v, _CANON_FUEL, data_sources._FUEL, data_sources._FUEL_VI)),
        "drivetrain": col("drivetrain").map(lambda v: _norm_cat(v, _CANON_DRIVE, data_sources._DRIVE_VI)),
        "seats": pd.to_numeric(col("seats"), errors="coerce"),
        "origin": col("origin").map(lambda v: _norm_cat(v, _CANON_ORIGIN, data_sources._ORIGIN_VI)),
        "province": col("province").map(_norm_province),
        "color": col("color").map(data_sources.norm_text),
        "price": col("price").map(_norm_price),
        "ingested_at": ts,
    })

    sids: List[str] = []
    for idx, raw_sid in enumerate(out["source_id"]):
        txt = "" if pd.isna(raw_sid) else str(raw_sid).strip()
        if not txt or txt.lower() in ("nan", "none"):
            txt = _det_id(out.iloc[idx].to_dict())
        sids.append(txt)
    out["source_id"] = sids
    return out[SNAPSHOT_COLS]


def validate_snapshot(df: pd.DataFrame, min_valid_ratio: float = 0.5) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Cổng kiểm định chất lượng dữ liệu trước khi ghi snapshot."""
    n_in = int(len(df))
    if n_in == 0:
        return pd.DataFrame(columns=SNAPSHOT_COLS), {"n_input": 0, "n_valid": 0, "n_dropped": 0, "valid_ratio": 1.0}
    d = df.copy()
    bad_km = d["mileage_km"].notna() & ((d["mileage_km"] <= 0) | (d["mileage_km"] > C.MAX_KM))
    d.loc[bad_km, "mileage_km"] = np.nan

    ok = (
        d["brand"].notna()
        & d["model"].notna()
        & d["source_id"].notna()
        & d["source_id"].astype(str).str.strip().ne("")
        & d["year"].notna()
        & d["year"].between(C.YEAR_MIN, C.YEAR_MAX)
        & d["price"].notna()
        & d["price"].between(C.PRICE_MIN_VND, C.PRICE_MAX_VND)
        & (d["seats"].isna() | (d["seats"] <= 16))
    )
    valid = d.loc[ok].drop_duplicates(subset=["source", "source_id"], keep="first").reset_index(drop=True)
    n_valid = int(len(valid))
    ratio = n_valid / n_in
    stats = {"n_input": n_in, "n_valid": n_valid, "n_dropped": n_in - n_valid, "valid_ratio": round(ratio, 4)}
    if ratio < min_valid_ratio:
        raise ValueError(
            f"Cổng kiểm định từ chối snapshot: chỉ {n_valid}/{n_in} dòng hợp lệ ({ratio:.1%} < ngưỡng {min_valid_ratio:.0%})."
        )
    return valid[SNAPSHOT_COLS], stats


def save_snapshot(
    valid_df: pd.DataFrame,
    source_name: str,
    ingested_dir: Path,
    origin: str = "",
    license_note: str = "",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Lưu snapshot CSV bất biến (chỉ ghi dòng chưa có trong Data/ingested/) và cập nhật manifest.json."""
    src = _slug_source(source_name)
    if valid_df is None or valid_df.empty:
        return {"source": src, "new_rows": 0, "file": None, "status": "no_new_rows"}
    seen = existing_keys(ingested_dir)
    keep_mask = [((str(s), str(sid)) not in seen) for s, sid in zip(valid_df["source"], valid_df["source_id"])]
    fresh = valid_df.loc[keep_mask].reset_index(drop=True)
    if fresh.empty:
        return {"source": src, "new_rows": 0, "file": None, "status": "no_new_rows"}

    csv_bytes = fresh[SNAPSHOT_COLS].to_csv(index=False).encode("utf-8")
    sha = hashlib.sha256(csv_bytes).hexdigest()
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
    filename = f"{date_tag}_{src}_{sha[:8]}.csv"
    if not dry_run:
        ingested_dir.mkdir(parents=True, exist_ok=True)
        (ingested_dir / filename).write_bytes(csv_bytes)
        manifest = load_manifest(ingested_dir)
        manifest["snapshots"].append({
            "file": filename,
            "source": src,
            "ingested_at": _utc_now(),
            "rows": int(len(fresh)),
            "sha256": sha,
            "origin": origin,
            "license": license_note,
        })
        save_manifest(ingested_dir, manifest)
    return {
        "source": src,
        "new_rows": int(len(fresh)),
        "file": filename,
        "sha256": sha,
        "status": "dry_run" if dry_run else "saved",
    }


def _records_from_feedback_logs(logs_dir: Path) -> List[Dict[str, Any]]:
    preds = {r.get("id"): r for r in _read_jsonl(logs_dir / "predictions.jsonl") if r.get("id")}
    rows: List[Dict[str, Any]] = []
    for fb in _read_jsonl(logs_dir / "feedback.jsonl"):
        pid = fb.get("id")
        pred = preds.get(pid)
        if not pid or not pred or not isinstance(pred.get("inputs"), dict):
            continue
        rows.append({**pred["inputs"], "source_id": f"fb-{pid}", "price": fb.get("actual_price")})
    return rows


def _records_from_contribution_logs(logs_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ct in _read_jsonl(logs_dir / "contributions.jsonl"):
        cid = ct.get("id")
        if not cid or not isinstance(ct.get("inputs"), dict):
            continue
        rows.append({**ct["inputs"], "source_id": f"ct-{cid}", "price": ct.get("actual_price")})
    return rows


def ingest_from_logs(logs_dir: Path, ingested_dir: Path, dry_run: bool = False) -> List[Dict[str, Any]]:
    """Chuyển dữ liệu giá thực tế từ predictions+feedback và contributions.jsonl thành snapshot đã kiểm định."""
    results: List[Dict[str, Any]] = []
    batches = (
        ("user_feedback", _records_from_feedback_logs(logs_dir), "logs/feedback.jsonl"),
        ("user_contribution", _records_from_contribution_logs(logs_dir), "logs/contributions.jsonl"),
    )
    for src, recs, origin in batches:
        if not recs:
            results.append({"source": src, "new_rows": 0, "file": None, "status": "no_new_rows", "validation": {"n_input": 0, "n_valid": 0, "n_dropped": 0, "valid_ratio": 1.0}})
            continue
        norm = normalize_records(pd.DataFrame(recs), source_name=src)
        valid, vstats = validate_snapshot(norm, min_valid_ratio=0.0)
        res = save_snapshot(valid, src, ingested_dir, origin=origin, license_note="user_submitted", dry_run=dry_run)
        res["validation"] = vstats
        results.append(res)
    return results


def _default_fetch(url: str, headers: Dict[str, str], timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _extract_json_path(obj: Any, json_path: str) -> Any:
    cur = obj
    if not json_path:
        return cur
    for part in json_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise ValueError(f"Không tìm thấy đường dẫn JSON '{json_path}' (tại '{part}').")
    return cur


def ingest_from_feed(
    feed_cfg: Dict[str, Any],
    ingested_dir: Path,
    fetch_fn: Optional[Callable[[str, Dict[str, str]], bytes]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Tải và kiểm định một feed HTTPS hợp lệ (csv_url hoặc json_api)."""
    name = _slug_source(feed_cfg.get("name") or "external_feed")
    url = str(feed_cfg.get("url") or "").strip()
    if not url.lower().startswith("https://"):
        raise ValueError(f"Feed '{name}' phải sử dụng URL https:// hợp lệ (nhận {url!r}).")
    kind = str(feed_cfg.get("kind") or "csv_url").strip().lower()
    if kind not in ("csv_url", "json_api"):
        raise ValueError(f"Feed '{name}' có kind không hợp lệ: {kind!r} (chỉ hỗ trợ csv_url, json_api).")

    headers: Dict[str, str] = {}
    auth_env = str(feed_cfg.get("auth_env") or "").strip()
    if auth_env:
        token = os.environ.get(auth_env, "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"

    fetcher = fetch_fn or _default_fetch
    raw_bytes = fetcher(url, headers)
    if kind == "csv_url":
        raw_df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    else:
        payload = json.loads(raw_bytes.decode("utf-8"))
        items = _extract_json_path(payload, str(feed_cfg.get("json_path") or "").strip())
        if not isinstance(items, list):
            raise ValueError(f"Feed JSON '{name}' phải trả về danh sách bản ghi (list).")
        raw_df = pd.DataFrame(items)

    norm = normalize_records(raw_df, source_name=name, column_map=feed_cfg.get("column_map"))
    min_ratio = float(feed_cfg.get("min_valid_ratio", 0.5))
    valid, vstats = validate_snapshot(norm, min_valid_ratio=min_ratio)
    res = save_snapshot(
        valid,
        name,
        ingested_dir,
        origin=url,
        license_note=str(feed_cfg.get("license") or ""),
        dry_run=dry_run,
    )
    res["validation"] = vstats
    return res


def _load_sources_config(sources_file: Path) -> List[Dict[str, Any]]:
    if not sources_file.exists():
        return []
    data = json.loads(sources_file.read_text(encoding="utf-8"))
    feeds = data.get("feeds") if isinstance(data, dict) else []
    return [f for f in (feeds or []) if isinstance(f, dict)]


def run_ingestion(
    sources_file: Optional[Path] = None,
    logs_dir: Optional[Path] = None,
    ingested_dir: Optional[Path] = None,
    extra_feeds: Optional[List[Dict[str, Any]]] = None,
    dry_run: bool = False,
    fetch_fn: Optional[Callable[[str, Dict[str, str]], bytes]] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline thu thập: logs người dùng + feed bật trong sources.json + extra_feeds."""
    idir = Path(ingested_dir) if ingested_dir else C.INGESTED_DIR
    ldir = Path(logs_dir) if logs_dir else C.LOGS
    sfile = Path(sources_file) if sources_file else (idir / SOURCES_FILE)

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    results.extend(ingest_from_logs(ldir, idir, dry_run=dry_run))

    feeds = [f for f in _load_sources_config(sfile) if f.get("enabled")]
    if extra_feeds:
        feeds.extend(extra_feeds)

    for feed in feeds:
        fname = str(feed.get("name") or "external_feed")
        try:
            results.append(ingest_from_feed(feed, idir, fetch_fn=fetch_fn, dry_run=dry_run))
        except Exception as e:  # noqa: BLE001
            errors.append({"source": fname, "error": str(e)})

    report = {
        "ran_at": _utc_now(),
        "dry_run": bool(dry_run),
        "results": results,
        "errors": errors,
        "new_rows_total": int(sum(r.get("new_rows", 0) for r in results)),
    }
    if not dry_run:
        idir.mkdir(parents=True, exist_ok=True)
        (idir / REPORT_FILE).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def ingestion_status(logs_dir: Optional[Path] = None, ingested_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Trạng thái kho dữ liệu thu thập tự động cho endpoint GET /api/ingestion."""
    idir = Path(ingested_dir) if ingested_dir else C.INGESTED_DIR
    ldir = Path(logs_dir) if logs_dir else C.LOGS
    manifest = load_manifest(idir)
    snaps = manifest.get("snapshots") or []
    seen = existing_keys(idir)

    pending_fb = sum(1 for r in _records_from_feedback_logs(ldir) if ("user_feedback", str(r["source_id"])) not in seen)
    pending_ct = sum(1 for r in _records_from_contribution_logs(ldir) if ("user_contribution", str(r["source_id"])) not in seen)
    feeds = _load_sources_config(idir / SOURCES_FILE)
    configured = [
        {"name": f.get("name"), "kind": f.get("kind"), "enabled": bool(f.get("enabled")), "license": f.get("license", "")}
        for f in feeds
    ]
    return {
        "ingested_dir": str(idir),
        "n_snapshots": len(snaps),
        "total_ingested_rows": int(sum(int(s.get("rows", 0)) for s in snaps)),
        "snapshots": snaps[-20:],
        "pending_feedback": int(pending_fb),
        "pending_contributions": int(pending_ct),
        "configured_feeds": configured,
    }
