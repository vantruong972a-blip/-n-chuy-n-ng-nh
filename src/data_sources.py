"""Đọc dữ liệu THẬT (bonbanh, chotot) và đưa về cùng một lược đồ chuẩn (canonical schema).

Chỉ chuẩn hóa tên cột / đơn vị / cách viết; KHÔNG xóa dòng nào ở bước này (việc loại dòng nằm trong
preprocess.py và đều có ghi lý do). File gốc trong Data/raw/ không bao giờ bị sửa.

Lược đồ chuẩn (một dòng = một tin rao):
  source, source_id, brand, model, variant, body_type, year, mileage_km, engine_capacity (lít),
  transmission, fuel_type, drivetrain, seats, origin, province, color, price (VND)
"""
import json
import re
import unicodedata

import numpy as np
import pandas as pd

import config as C

CANON_COLS = ["source", "source_id", "brand", "model", "variant", "body_type", "year", "mileage_km",
              "engine_capacity", "transmission", "fuel_type", "drivetrain", "seats", "origin", "province",
              "color", "price"]

_BRAND_FIX = {"mercedes": "mercedes-benz", "mercedes benz": "mercedes-benz", "landrover": "land rover",
              "rolls": "rolls-royce", "rolls royce": "rolls-royce", "alfa": "alfa romeo",
              "aston": "aston martin", "lynk co": "lynk & co", "lynk&co": "lynk & co", "hãng khác": "other"}
_BODY = {"sedan": "sedan", "suv": "suv_crossover", "crossover": "suv_crossover", "suv / cross over": "suv_crossover",
         "hatchback": "hatchback", "pickup": "pickup", "pick-up (bán tải)": "pickup", "van": "van",
         "minivan (mpv)": "mpv", "coupe": "coupe", "coupe (2 cửa)": "coupe", "convertible": "convertible",
         "mui trần": "convertible", "wagon": "other", "kiểu dáng khác": "other"}
_BODY_VI = {"sedan": "sedan", "suv": "suv_crossover", "crossover": "suv_crossover", "hatchback": "hatchback",
            "bán tải / pickup": "pickup", "van/minivan": "van", "coupe": "coupe",
            "convertible/cabriolet": "convertible", "wagon": "other", "truck": "other"}
_TRANS = {"automatic": "automatic", "manual": "manual", "semi-automatic": "semi_automatic"}
_TRANS_VI = {"số tự động": "automatic", "số tay": "manual", "số hỗn hợp": "semi_automatic"}
_FUEL = {"gasoline": "gasoline", "diesel": "diesel", "hybrid": "hybrid", "động cơ hybrid": "hybrid",
         "electric": "electric"}
_FUEL_VI = {"xăng": "gasoline", "diesel": "diesel", "dầu": "diesel", "điện": "electric", "hybrid": "hybrid"}
_BONBANH_URL_RE = r"bonbanh\.com/xe-([a-z0-9_.+]+)-([a-z0-9_.+]+)(?:-.*)?-(\d+)$"
_DRIVE_VI = {"fwd - dẫn động cầu trước": "fwd", "rfd - dẫn động cầu sau": "rwd",
             "awd - 4 bánh toàn thời gian": "awd", "4wd - dẫn động 4 bánh": "4wd", "4wd hoặc awd": "awd"}
_ORIGIN_VI = {"lắp ráp trong nước": "domestic", "nhập khẩu": "imported"}
_PROVINCE_ALIASES = {
    "tp-hcm": "tp-ho-chi-minh", "hcm": "tp-ho-chi-minh", "ho-chi-minh": "tp-ho-chi-minh",
    "sai-gon": "tp-ho-chi-minh", "vung-tau": "ba-ria-vung-tau", "ba-ria": "ba-ria-vung-tau",
    "hue": "thua-thien-hue", "daklak": "dak-lak", "dac-lac": "dak-lak", "daknong": "dak-nong",
}

PROVINCES = """ha-noi tp-ho-chi-minh hai-phong da-nang can-tho an-giang ba-ria-vung-tau bac-giang bac-kan bac-lieu
bac-ninh ben-tre binh-dinh binh-duong binh-phuoc binh-thuan ca-mau cao-bang dak-lak dak-nong dien-bien dong-nai
dong-thap gia-lai ha-giang ha-nam ha-tinh hai-duong hau-giang hoa-binh hung-yen khanh-hoa kien-giang kon-tum
lai-chau lam-dong lang-son lao-cai long-an nam-dinh nghe-an ninh-binh ninh-thuan phu-tho phu-yen quang-binh
quang-nam quang-ngai quang-ninh quang-tri soc-trang son-la tay-ninh thai-binh thai-nguyen thanh-hoa
thua-thien-hue tien-giang tra-vinh tuyen-quang vinh-long vinh-phuc yen-bai""".split()
_PROV_SORTED = sorted(PROVINCES, key=len, reverse=True)  # khớp slug dài nhất trước
_ADDR_PROV_SORTED = sorted(set(PROVINCES) | set(_PROVINCE_ALIASES), key=len, reverse=True)


def norm_text(s) -> str | float:
    """Chữ thường, '-'/'_' -> khoảng trắng, gọn khoảng trắng. NaN giữ nguyên."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    t = re.sub(r"\s+", " ", re.sub(r"[-_]", " ", str(s).lower())).strip()
    return t if t else np.nan


def norm_brand(s):
    t = unicodedata.normalize("NFC", s).lower().strip() if isinstance(s, str) else ""
    t = re.sub(r"\s+", " ", t)
    if not t:
        return np.nan
    t = _BRAND_FIX.get(t, t)
    return t


def norm_model(s):
    t = norm_text(s)
    if isinstance(t, float):
        return t
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"\s+(class|series)$", "", t)           # "c class" -> "c", "3 series" -> "3"
    return "other" if t in ("dòng", "dong", "dòng khác", "khác", "khac") else t


def province_from_url(url) -> str | float:
    """Chotot đặt tỉnh/thành ở cuối slug địa điểm của URL, vd .../mua-ban-oto-cu-sdca1-quan-8-tp-ho-chi-minh/123.htm"""
    m = re.search(r"sdca1-([^/]+)/", str(url))
    if not m:
        return np.nan
    slug = m.group(1)
    for p in _PROV_SORTED:
        if slug == p or slug.endswith("-" + p):
            return p
    return np.nan


def _variant_bonbanh(name, brand, model, year):
    """Phiên bản = phần còn lại của tiêu đề sau khi bỏ hãng, dòng xe, năm, dung tích, hộp số (vd 'accent 1 4 ath 2018' -> 'ath')."""
    t = norm_text(name)
    if isinstance(t, float):
        return np.nan
    toks = t.split()
    if toks and toks[-1] == str(year):
        toks = toks[:-1]
    drop = set(str(norm_text(brand)).split()) | set(str(norm_text(model)).split()) | {"xe", "sh", "mt", "at", "cvt", "l"}
    rest, prev_num = [], False
    for w in toks:
        is_num = w.isdigit()
        if not is_num and prev_num and re.fullmatch(r"\d[a-z]+", w):   # '2 0e' đã tách thành '2','0e': bỏ chữ số thập phân của dung tích
            w = w[1:]
        prev_num = is_num
        if is_num or w in drop or re.fullmatch(r"\dx\d", w):          # bỏ số, từ đã có ở cột khác, '4x2/4x4' (cầu dẫn động)
            continue
        rest.append(w)
    return " ".join(rest) if rest else np.nan


def load_bonbanh(path=None) -> pd.DataFrame:
    path = path or C.RAW_FILES["bonbanh"]
    with open(path, encoding="utf-8") as f:
        raw = pd.DataFrame(json.load(f))
    out = pd.DataFrame({
        "source": "bonbanh",
        "source_id": raw["source_url"].astype(str).str.extract(r"(\d+)$")[0],
        "brand": raw["brand"].map(norm_brand),
        "model": raw["model"].map(norm_model),
        "variant": [_variant_bonbanh(n, b, m, y) for n, b, m, y in zip(raw["name"], raw["brand"], raw["model"], raw["year"])],
        "body_type": raw["type"].str.lower().map(_BODY),
        "year": pd.to_numeric(raw["year"], errors="coerce"),
        "mileage_km": pd.to_numeric(raw["km_driven"], errors="coerce"),
        "engine_capacity": pd.to_numeric(raw["engine_capacity"], errors="coerce"),
        "transmission": raw["transmission"].str.lower().map(_TRANS),
        "fuel_type": raw["fuels"].str.lower().map(_FUEL),
        "drivetrain": raw["wheel_drive"].str.lower(),
        "seats": pd.to_numeric(raw["seats"], errors="coerce"),
        "origin": raw["origin"].str.lower(),
        "province": np.nan,                       # bonbanh (bản crawl này) không có địa điểm
        "color": raw["external_color"].map(norm_text),
        "price": pd.to_numeric(raw["price"], errors="coerce"),
    })
    return out[CANON_COLS]


def load_chotot(path=None) -> pd.DataFrame:
    path = path or C.RAW_FILES["chotot"]
    raw = pd.read_csv(path)
    out = pd.DataFrame({
        "source": "chotot",
        "source_id": raw["url"].astype(str).str.extract(r"/(\d+)\.htm")[0],
        "brand": raw["brand"].map(norm_brand),
        "model": raw["model"].map(norm_model),
        "variant": np.nan,                        # chotot không có phiên bản
        "body_type": raw["type"].str.lower().map(_BODY),
        "year": pd.to_numeric(raw["date"], errors="coerce"),   # cột 'date' thực chất là NĂM SẢN XUẤT
        "mileage_km": pd.to_numeric(raw["km_driven"], errors="coerce"),
        "engine_capacity": pd.to_numeric(raw["engine_capacity"], errors="coerce"),
        "transmission": raw["transmission"].str.lower().map(_TRANS),   # giá trị lạ như '5' -> NaN
        "fuel_type": raw["fuel"].str.lower().map(_FUEL),
        "drivetrain": np.nan,
        "seats": pd.to_numeric(raw["seats"], errors="coerce"),
        "origin": raw["origin"].str.lower(),
        "province": raw["url"].map(province_from_url),
        "color": np.nan,
        "price": pd.to_numeric(raw["prices"], errors="coerce"),
    })
    return out[CANON_COLS]


def province_from_address(addr) -> str | float:
    """Trích slug tỉnh/thành từ địa chỉ tiếng Việt của người bán (vd '... Quận Gò Vấp. TP HCM' -> 'tp-ho-chi-minh')."""
    if addr is None or (isinstance(addr, float) and np.isnan(addr)):
        return np.nan
    s = unicodedata.normalize("NFKD", str(addr)).replace("đ", "d").replace("Đ", "d")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    for p in _ADDR_PROV_SORTED:
        if slug == p or slug.endswith("-" + p):
            return _PROVINCE_ALIASES.get(p, p)
    return np.nan


def parse_vnd_price(s) -> float:
    """Đổi chuỗi giá tiếng Việt ('4 Tỷ 286 Triệu', '885 Triệu') sang số VND."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    t = str(s).strip()
    ty = re.search(r"(\d+(?:[.,]\d+)?)\s*Tỷ", t, re.I)
    tr = re.search(r"(\d+(?:[.,]\d+)?)\s*Triệu", t, re.I)
    if not ty and not tr:
        return np.nan
    val = 0.0
    if ty:
        val += float(ty.group(1).replace(",", ".")) * 1e9
    if tr:
        val += float(tr.group(1).replace(",", ".")) * 1e6
    return val


def _parse_engine_vi(s) -> tuple[str | float, float]:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return (np.nan, np.nan)
    fl = unicodedata.normalize("NFC", str(s)).strip().lower()
    if fl.startswith("xăng"):
        fuel = "gasoline"
    elif fl.startswith("dầu"):
        fuel = "diesel"
    elif fl.startswith("hybrid"):
        fuel = "hybrid"
    elif fl.startswith("điện"):
        fuel = "electric"
    else:
        fuel = np.nan
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*l\b", fl)
    return (fuel, float(m.group(1).replace(",", ".")) if m else np.nan)


def _nfc_lower(s: pd.Series) -> pd.Series:
    return s.map(lambda x: unicodedata.normalize("NFC", x).lower().strip() if isinstance(x, str) else np.nan)


def load_bonbanh_2023(path=None, seller_path=None) -> pd.DataFrame:
    """Đọc dữ liệu Bonbanh 2023 (bonbanh_2023_cars.csv + bonbanh_2023_sellers.csv nếu có) về lược đồ chuẩn."""
    path = path or C.RAW_FILES["bonbanh_2023"]
    raw = pd.read_csv(path, low_memory=False)
    sel_p = seller_path or C.RAW_FILES.get("bonbanh_2023_sellers")
    if sel_p and sel_p.exists():
        sel = pd.read_csv(sel_p, low_memory=False).drop_duplicates("Mã tin")
        sel_map = sel.set_index("Mã tin")["Địa chỉ"].map(province_from_address)
        province = raw["Mã tin"].map(sel_map)
    else:
        province = np.nan
    eng = raw["Động cơ"].map(_parse_engine_vi)
    yr = pd.to_numeric(raw["Năm sản xuất"], errors="coerce")
    km_str = raw["Số Km đã đi"].astype(str).str.replace(",", "", regex=False).str.extract(r"(\d+(?:\.\d+)?)")[0]
    seats_str = raw["Số chỗ ngồi"].astype(str).str.extract(r"(\d+)")[0]
    out = pd.DataFrame({
        "source": "bonbanh_2023",
        "source_id": raw["Mã tin"].astype(str).str.strip(),
        "brand": raw["Hãng"].map(norm_brand),
        "model": raw["Grade"].map(norm_model),
        "variant": [_variant_bonbanh(n, b, m, "" if pd.isna(y) else int(y))
                    for n, b, m, y in zip(raw["Tên xe"], raw["Hãng"], raw["Grade"], yr)],
        "body_type": _nfc_lower(raw["Dòng xe"]).map(_BODY_VI),
        "year": yr,
        "mileage_km": pd.to_numeric(km_str, errors="coerce"),
        "engine_capacity": [x[1] for x in eng],
        "transmission": _nfc_lower(raw["Hộp số"]).map(_TRANS_VI),
        "fuel_type": [x[0] for x in eng],
        "drivetrain": _nfc_lower(raw["Dẫn động"]).map(_DRIVE_VI),
        "seats": pd.to_numeric(seats_str, errors="coerce"),
        "origin": _nfc_lower(raw["Xuất xứ"]).map(_ORIGIN_VI),
        "province": province,
        "color": raw["Màu ngoại thất"].map(norm_text),
        "price": raw["Giá"].map(parse_vnd_price),
    })
    return out[CANON_COLS]


def _extract_bonbanh_url(urls: pd.Series):
    """Trích (brand, model, source_id) từ URL tin rao bonbanh.com/xe-<hãng>-<dòng>-...-<id>."""
    m = urls.astype(str).str.extract(_BONBANH_URL_RE)
    return (
        m[0].str.replace("_", " ", regex=False).map(norm_brand),
        m[1].str.replace("_", " ", regex=False).map(norm_model),
        m[2].astype(str),
    )


def load_bonbanh_2025_apr(path=None) -> pd.DataFrame:
    """Đọc tin xe đời 2024–2025 từ bonbanh_2025_apr.csv (lọc 2024–2025 để tránh lệch thời điểm với xe <=2023)."""
    path = path or C.RAW_FILES["bonbanh_2025_apr"]
    raw = pd.read_csv(path, low_memory=False)
    yr = pd.to_numeric(raw["Năm sản xuất"], errors="coerce")
    mask = yr.isin([2024, 2025])
    raw, yr = raw.loc[mask].reset_index(drop=True), yr.loc[mask].reset_index(drop=True)
    brand, model, sid = _extract_bonbanh_url(raw["Detail URL"])
    eng = raw["Động cơ"].map(_parse_engine_vi)
    km_str = raw["Số Km đã đi"].astype(str).str.replace(",", "", regex=False).str.extract(r"(\d+(?:\.\d+)?)")[0]
    seats_str = raw["Số chỗ ngồi"].astype(str).str.extract(r"(\d+)")[0]
    out = pd.DataFrame({
        "source": "bonbanh_2024_2025",
        "source_id": sid,
        "brand": brand,
        "model": model,
        "variant": [_variant_bonbanh(n, b, m, "" if pd.isna(y) else int(y))
                    for n, b, m, y in zip(raw["Name"], brand, model, yr)],
        "body_type": _nfc_lower(raw["Kiểu dáng"]).map(_BODY_VI),
        "year": yr,
        "mileage_km": pd.to_numeric(km_str, errors="coerce"),
        "engine_capacity": [x[1] for x in eng],
        "transmission": _nfc_lower(raw["Hộp số"]).map(_TRANS_VI),
        "fuel_type": [x[0] for x in eng],
        "drivetrain": _nfc_lower(raw["Dẫn động"]).map(_DRIVE_VI),
        "seats": pd.to_numeric(seats_str, errors="coerce"),
        "origin": _nfc_lower(raw["Xuất xứ"]).map(_ORIGIN_VI),
        "province": raw["Location"].map(province_from_address),
        "color": raw["Màu ngoại thất"].map(norm_text),
        "price": raw["Price"].map(parse_vnd_price),
    })
    return out[CANON_COLS]


def load_bonbanh_2024_2025(path=None) -> pd.DataFrame:
    """Đọc tin xe đời 2024–2025 từ bonbanh_2024_2025_cars.csv (lọc 2024–2025 để tránh lệch thời điểm với xe <=2023)."""
    path = path or C.RAW_FILES["bonbanh_2024_2025"]
    raw = pd.read_csv(path, low_memory=False)
    yr = pd.to_numeric(raw["year"], errors="coerce")
    raw, yr = raw.loc[yr.isin([2024, 2025])].reset_index(drop=True), yr.loc[yr.isin([2024, 2025])].reset_index(drop=True)
    out = pd.DataFrame({
        "source": "bonbanh_2024_2025",
        "source_id": raw["listing_id"].astype(str).str.strip(),
        "brand": raw["brand"].map(norm_brand),
        "model": raw["model"].map(norm_model),
        "variant": raw["trim"].map(norm_text),
        "body_type": _nfc_lower(raw["body_type"]).map(_BODY_VI),
        "year": yr,
        "mileage_km": pd.to_numeric(raw["mileage_km"], errors="coerce"),
        "engine_capacity": pd.to_numeric(raw["engine_l"], errors="coerce"),
        "transmission": _nfc_lower(raw["transmission"]).map(_TRANS_VI),
        "fuel_type": _nfc_lower(raw["fuel"]).map(_FUEL_VI),
        "drivetrain": _nfc_lower(raw["drivetrain"]).map(_DRIVE_VI),
        "seats": pd.to_numeric(raw["seats"], errors="coerce"),
        "origin": _nfc_lower(raw["origin"]).map(_ORIGIN_VI),
        "province": raw["province"].map(province_from_address),
        "color": raw["exterior_color"].map(norm_text),
        "price": pd.to_numeric(raw["price_vnd"], errors="coerce"),
    })
    return out[CANON_COLS]


def load_bonbanh_2025_dec(path=None) -> pd.DataFrame:
    """Đọc tin xe đời 2024–2025 từ bonbanh_2025_dec.csv (lọc 2024–2025 để tránh lệch thời điểm với xe <=2023)."""
    path = path or C.RAW_FILES["bonbanh_2025_dec"]
    raw = pd.read_csv(path, low_memory=False)
    yr = pd.to_numeric(raw["nam_sx"], errors="coerce")
    mask = yr.isin([2024, 2025])
    raw, yr = raw.loc[mask].reset_index(drop=True), yr.loc[mask].reset_index(drop=True)
    brand, model, sid = _extract_bonbanh_url(raw["url"])
    eng = raw["dong_co"].map(_parse_engine_vi)
    out = pd.DataFrame({
        "source": "bonbanh_2024_2025",
        "source_id": sid,
        "brand": brand,
        "model": model,
        "variant": [_variant_bonbanh(n, b, m, "" if pd.isna(y) else int(y))
                    for n, b, m, y in zip(raw["ten_xe"], brand, model, yr)],
        "body_type": _nfc_lower(raw["kieu_dang"]).map(_BODY_VI),
        "year": yr,
        "mileage_km": pd.to_numeric(raw["so_km_da_di"], errors="coerce"),
        "engine_capacity": [x[1] for x in eng],
        "transmission": _nfc_lower(raw["hop_so"]).map(_TRANS_VI),
        "fuel_type": [x[0] for x in eng],
        "drivetrain": _nfc_lower(raw["dan_dong"]).map(_DRIVE_VI),
        "seats": pd.to_numeric(raw["so_cho_ngoi"], errors="coerce"),
        "origin": _nfc_lower(raw["xuat_xu"]).map(_ORIGIN_VI),
        "province": np.nan,
        "color": raw["mau_ngoai_that"].map(norm_text),
        "price": pd.to_numeric(raw["gia_ban_number"], errors="coerce"),
    })
    return out[CANON_COLS]


def load_ingested(ingested_dir=None) -> pd.DataFrame:
    """Đọc các snapshot dữ liệu mới đã qua kiểm định trong Data/ingested/*.csv (nếu có)."""
    from pathlib import Path

    idir = Path(ingested_dir) if ingested_dir else C.INGESTED_DIR
    if not idir.is_dir():
        return pd.DataFrame(columns=CANON_COLS)
    files = sorted(p for p in idir.glob("*.csv") if p.is_file() and p.stat().st_size > 0)
    if not files:
        return pd.DataFrame(columns=CANON_COLS)
    num_cols = ("year", "mileage_km", "engine_capacity", "seats", "price")
    frames = []
    for p in files:
        df = pd.read_csv(p, low_memory=False)
        for col in CANON_COLS:
            if col not in df.columns:
                df[col] = np.nan
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        frames.append(df[CANON_COLS])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CANON_COLS)


def load_all() -> pd.DataFrame:
    """Gộp các nguồn có trong Data/raw/ và Data/ingested/. Thiếu tất cả file -> báo lỗi rõ ràng, có hướng dẫn tải."""
    parts = []
    # Đọc bonbanh_2025_apr và bonbanh_2024_2025 (có province) trước bonbanh_2025_dec, và bonbanh_2023 trước bonbanh (~2022).
    loaders = (
        ("bonbanh_2025_apr", load_bonbanh_2025_apr),
        ("bonbanh_2024_2025", load_bonbanh_2024_2025),
        ("bonbanh_2025_dec", load_bonbanh_2025_dec),
        ("bonbanh_2023", load_bonbanh_2023),
        ("bonbanh", load_bonbanh),
        ("chotot", load_chotot),
    )
    for name, loader in loaders:
        if name in C.RAW_FILES and C.RAW_FILES[name].exists():
            parts.append(loader())
    ing = load_ingested()
    if not ing.empty:
        parts.append(ing)
    if not parts:
        raise FileNotFoundError(
            f"Không thấy dữ liệu trong {C.RAW_DIR}. Chạy: python scripts/download_data.py")
    return pd.concat(parts, ignore_index=True)
