"""Tải ảnh MINH HỌA dòng xe từ Wikimedia Commons (chỉ ảnh giấy phép tự do), ghi tác giả và giấy phép.

Chạy trên máy CÓ Internet (không chạy được trong môi trường bị chặn mạng):
    python scripts/fetch_car_images.py --top 120          # 120 dòng xe nhiều tin nhất
    python scripts/fetch_car_images.py --only toyota/vios # chỉ một dòng
    python scripts/fetch_car_images.py --dry-run          # chỉ in truy vấn, không tải
    python scripts/fetch_car_images.py --drop toyota/vios # xóa ảnh/dòng ghi nguồn bị chọn sai

Thứ tự ưu tiên nguồn ảnh: (1) Wikimedia Commons giấy phép tự do; (2) chỉ khi không có, mới dùng link ảnh tự chọn:
    python scripts/fetch_car_images.py --add kia/rondo --url https://.../anh.jpg --author "..." --license "..."
        (thử Wikimedia trước; thêm --force-url để dùng thẳng link)
    hoặc ghi sẵn nhiều link vào Data/images/manual_urls.csv (cột model,url,author,license); lần chạy thường sẽ chỉ
    dùng các link này cho dòng xe mà Wikimedia không có ảnh.

Kết quả:
    Data/images/<hãng>/<dòng>.jpg|png     ảnh 640 px
    Data/images/CREDITS.csv               hãng, dòng, file, tiêu đề, tác giả, giấy phép, link giấy phép, link trang ảnh
    Data/images/review.html               trang xem lại toàn bộ ảnh + nguồn để kiểm tra bằng mắt

Lưu ý quan trọng:
- Đây là ảnh minh họa của DÒNG xe, không phải ảnh của chiếc xe trong tin rao, và có thể khác đời/phiên bản.
  Giao diện luôn ghi rõ điều này kèm tác giả, giấy phép, link nguồn.
- Chương trình chọn ảnh bằng bộ lọc (giấy phép, tiêu đề, kích thước) chứ không "nhìn" ảnh, nên CÓ THỂ chọn sai.
  Hãy mở review.html, thấy ảnh nào sai thì chạy --drop hãng/dòng.
- Tuân thủ chính sách của Wikimedia: User-Agent mô tả, giới hạn tốc độ, không tải hàng loạt song song.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "CarPriceMLOpsStudentProject/1.0 (educational project; image illustrations with attribution)"
THUMB_WIDTH = 640
MIN_WIDTH = 800                      # ảnh gốc tối thiểu, để thumbnail 640 px không bị phóng to
MAX_MODEL_YEAR = 2025                # phạm vi dữ liệu tới năm 2025
RELAXED = False                      # --relaxed: nới lỏng tên liền kề, mô tả ảnh, tỷ lệ, số kết quả (giấy phép và từ khóa tiêu đề vẫn giữ)
ASPECT_RANGE = (1.2, 2.3)            # ảnh ngang (ngoại thất xe), loại ảnh dọc/vuông
CREDIT_FIELDS = ["brand", "model", "file", "title", "author", "license", "license_url", "source_url"]

# Tên gọi khác / lỗi chính tả trong dữ liệu để tìm đúng xe trên Wikimedia Commons (vẫn lưu dưới khóa (hãng, dòng) gốc).
QUERY_ALIASES: Dict[tuple, List[tuple]] = {
    ("mitsubishi", "jolie"): [("mitsubishi", "jolie"), ("mitsubishi", "freeca"), ("mitsubishi", "kuda"), ("mitsubishi", "adventure")],
    ("daihatsu", "citivan"): [("daihatsu", "citivan"), ("daihatsu", "zebra"), ("daihatsu", "espass"), ("daihatsu", "hijet")],
    ("daewoo", "gentrax"): [("daewoo", "gentra"), ("daewoo", "kalos")],
    ("suzuki", "grand"): [("suzuki", "grand vitara")],
    ("suzuki", "balenno"): [("suzuki", "baleno")],
    ("chrysler", "ptcruise"): [("chrysler", "pt cruiser")],
    ("daewoo", "karando"): [("daewoo", "korando"), ("ssangyong", "korando")],
    ("ford", "acononline"): [("ford", "econoline"), ("ford", "e-series")],
    ("zotye", "z8"): [("zotye", "t700"), ("zotye", "z8")],
    ("tobe", "mcar"): [("tobe", "mcar"), ("geely", "panda")],
    ("dongben", "db x30"): [("shineray", "x30"), ("jinbei", "x30"), ("dongben", "x30")],
    ("hyundai", "emighty"): [("hyundai", "mighty")],
    ("uaz", "simbir"): [("uaz", "simbir"), ("uaz", "3162")],
    ("toyota", "solara"): [("toyota", "camry solara"), ("toyota", "solara")],
    ("baic", "beijing x7"): [("beijing", "x7"), ("baic", "x7")],
    ("mekong", "pronto"): [("mekong", "pronto"), ("pyeonghwa", "ppeokkugi"), ("shuguang", "dawn")],
    ("mekong", "premio"): [("mekong", "premio"), ("pyeonghwa", "ppeokkugi")],
    ("peugeot", "107"): [("peugeot", "107")],
    ("vinfast", "herio"): [("vinfast", "vf e34")],
    ("vinfast", "herio green"): [("vinfast", "vf e34")],
    ("mitsubishi", "xfc"): [("mitsubishi", "xforce")],
    ("teraco", "tera v"): [("teraco", "tera-v")],
}

# Danh mục Wikimedia Commons trực tiếp (bỏ qua CirrusSearch hay bị quá tải), dùng cho các dòng thiếu/cần làm mới đời <= 2025.
CATEGORY_HINTS: Dict[tuple, List[str]] = {
    # Dòng xe đời 2023-2025 và các dòng còn thiếu
    ("ford", "territory"): ["Ford Territory (China)", "Ford Equator Sport", "Ford Territory"],
    ("toyota", "veloz"): ["Toyota Veloz", "Toyota Avanza (W100)"],
    ("toyota", "yaris cross"): ["Toyota Yaris Cross (AC200)", "Toyota Yaris Cross"],
    ("vinfast", "vf3"): ["VinFast VF 3"],
    ("vinfast", "vf5"): ["VinFast VF 5"],
    ("vinfast", "vf6"): ["VinFast VF 6"],
    ("vinfast", "vf7"): ["VinFast VF 7"],
    ("vinfast", "vf8"): ["VinFast VF 8"],
    ("vinfast", "vf9"): ["VinFast VF 9"],
    ("vinfast", "limo green"): ["VinFast Limo Green"],
    ("vinfast", "herio"): ["VinFast VF e34"],
    ("vinfast", "herio green"): ["VinFast VF e34"],
    ("volkswagen", "viloran"): ["Volkswagen Viloran"],
    ("volkswagen", "teramont x"): ["Volkswagen Teramont X", "Volkswagen Atlas Cross Sport"],
    ("volkswagen", "t cross"): ["Volkswagen T-Cross"],
    ("volkswagen", "touareg"): ["Volkswagen Touareg"],
    ("volkswagen", "virtus"): ["Volkswagen Virtus"],
    ("hyundai", "stargazer"): ["Hyundai Stargazer"],
    ("hyundai", "custin"): ["Hyundai Custo", "Hyundai Custin"],
    ("hyundai", "venue"): ["Hyundai Venue"],
    ("hyundai", "palisade"): ["Hyundai Palisade"],
    ("hyundai", "ioniq 5"): ["Hyundai Ioniq 5"],
    ("hyundai", "porter"): ["Hyundai Porter"],
    ("hyundai", "hd"): ["Hyundai Mighty", "Hyundai HD"],
    ("hyundai", "h 100"): ["Hyundai Porter", "Hyundai Grace"],
    ("hyundai", "libero"): ["Hyundai Libero"],
    ("hyundai", "grace"): ["Hyundai Grace"],
    ("hyundai", "xcent"): ["Hyundai Xcent"],
    ("mg", "5"): ["MG 5 (second generation)", "MG 5"],
    ("mg", "7"): ["MG 7 (second generation)", "MG 7"],
    ("mg", "g50"): ["Maxus G50", "MG G50"],
    ("mg", "rx5"): ["Roewe RX5", "MG RX5"],
    ("mitsubishi", "xforce"): ["Mitsubishi Xforce"],
    ("mitsubishi", "xfc"): ["Mitsubishi Xforce"],
    ("mitsubishi", "canter"): ["Mitsubishi Fuso Canter", "Fuso Canter"],
    ("mitsubishi", "montero"): ["Mitsubishi Pajero", "Mitsubishi Montero"],
    ("mitsubishi", "grunder"): ["Mitsubishi Galant (ninth generation)", "Mitsubishi Galant", "Mitsubishi Grunder"],
    ("kia", "frontier"): ["Kia Bongo III", "Kia Bongo", "Kia K2700"],
    ("kia", "k3000s"): ["Kia Bongo III", "Kia Bongo", "Kia K3000"],
    ("kia", "k2700"): ["Kia Bongo III", "Kia Bongo", "Kia K2700"],
    ("kia", "bongo"): ["Kia Bongo III", "Kia Bongo"],
    ("kia", "ray"): ["Kia Ray"],
    ("suzuki", "super carry truck"): ["Suzuki Carry"],
    ("suzuki", "carry"): ["Suzuki Carry"],
    ("suzuki", "jimny"): ["Suzuki Jimny (fourth generation)", "Suzuki Jimny"],
    ("suzuki", "fronx"): ["Suzuki Fronx"],
    ("suzuki", "baleno"): ["Suzuki Baleno (WB)", "Suzuki Baleno"],
    ("nissan", "kicks"): ["Nissan Kicks"],
    ("nissan", "primera"): ["Nissan Primera"],
    ("mercedes-benz", "eqs"): ["Mercedes-Benz V297", "Mercedes-Benz EQS"],
    ("mercedes-benz", "eqb"): ["Mercedes-Benz X243", "Mercedes-Benz EQB"],
    ("mercedes-benz", "eqe"): ["Mercedes-Benz V295", "Mercedes-Benz EQE"],
    ("geely", "monjaro"): ["Geely Xingyue L", "Geely Monjaro"],
    ("geely", "coolray"): ["Geely Binyue", "Geely Coolray"],
    ("geely", "ex5"): ["Geely Galaxy E5", "Geely EX5"],
    ("omoda", "c5"): ["Chery Omoda 5", "Omoda 5"],
    ("jaecoo", "j7"): ["Chery Tansuo 06", "Jaecoo J7", "Jaecoo 7"],
    ("lynk & co", "01"): ["Lynk & Co 01"],
    ("lynk & co", "03"): ["Lynk & Co 03"],
    ("lynk & co", "06"): ["Lynk & Co 06"],
    ("skoda", "kushaq"): ["Škoda Kushaq", "Skoda Kushaq"],
    ("skoda", "kodiaq"): ["Škoda Kodiaq", "Skoda Kodiaq"],
    ("skoda", "slavia"): ["Škoda Slavia", "Skoda Slavia"],
    ("skoda", "karoq"): ["Škoda Karoq", "Skoda Karoq"],
    ("porsche", "taycan"): ["Porsche Taycan"],
    ("volvo", "ec40"): ["Volvo C40", "Volvo EC40"],
    ("subaru", "wrx"): ["Subaru WRX"],
    ("subaru", "crosstrek"): ["Subaru Crosstrek", "Subaru XV"],
    ("subaru", "brz"): ["Subaru BRZ"],
    ("mclaren", "650s"): ["McLaren 650S"],
    ("mclaren", "765lt"): ["McLaren 765LT"],
    ("lamborghini", "aventador"): ["Lamborghini Aventador"],
    ("byd", "seal 5"): ["BYD Destroyer 05", "BYD Seal 05"],
    ("byd", "sealion 6"): ["BYD Song Plus", "BYD Seal U"],
    ("byd", "sealion 8"): ["BYD Tang"],
    ("byd", "han"): ["BYD Han"],
    ("byd", "seal"): ["BYD Seal"],
    ("byd", "atto 3"): ["BYD Yuan Plus", "BYD Atto 3"],
    ("byd", "m6"): ["BYD e6", "BYD Song Max"],
    ("wuling", "bingo"): ["Wuling Binguo", "Wuling Bingo"],
    ("hongqi", "e hs9"): ["Hongqi E-HS9"],
    ("hongqi", "h9"): ["Hongqi H9"],
    ("haval", "jolion"): ["Haval Jolion"],
    ("gac", "m8"): ["GAC Trumpchi M8", "GAC Trumpchi GM8", "Trumpchi M8", "GAC M8"],
    ("gac", "m6"): ["Trumpchi M6", "GAC M6"],
    ("tank", "300"): ["Tank 300"],
    ("tank", "500"): ["Tank 500"],
    ("bestune", "xiaoma"): ["Bestune Pony"],
    ("audi", "e tron gt"): ["Audi e-tron GT"],
    ("audi", "s8"): ["Audi S8"],
    ("audi", "q6"): ["Audi Q6"],
    ("mini", "countryman"): ["Mini Countryman"],
    ("mini", "convertible"): ["Mini Convertible", "Mini Cabrio"],
    ("iveco", "daily"): ["Iveco Daily"],
    ("jrd", "daily"): ["Iveco Daily"],
    ("isuzu", "npr"): ["Isuzu Elf", "Isuzu N-Series"],
    ("isuzu", "nmr"): ["Isuzu Elf", "Isuzu N-Series"],
    ("isuzu", "frr"): ["Isuzu Forward", "Isuzu F-Series"],
    ("isuzu", "fvm"): ["Isuzu Forward", "Isuzu F-Series"],
    ("hino", "500"): ["Hino Ranger", "Hino 500"],
    ("hino", "300"): ["Hino Dutro", "Hino 300"],
    ("gaz", "gazele"): ["GAZelle", "GAZelle Next"],
    ("gaz", "gazelle"): ["GAZelle", "GAZelle Next"],
    ("gaz", "3308"): ["GAZ-3308"],
    ("dongben", "srm x30"): ["Jinbei Haise X30", "SRM X30"],
    ("thaco", "ollin"): ["Foton Ollin"],
    ("thaco", "forland"): ["Foton Forland"],
    ("thaco", "auman"): ["Foton Auman"],
    ("thaco", "aumark"): ["Foton Aumark"],
    ("thaco", "foton"): ["Foton Aumark", "Foton Ollin"],
    ("thaco", "frontier"): ["Kia Bongo III", "Kia Bongo"],
    ("thaco", "frontier van"): ["Kia Bongo III", "Kia Bongo"],
    ("brilliance", "v7"): ["Brilliance V7"],
    ("baic", "q7"): ["Changhe Q7", "BAIC Q7"],
    ("daewoo", "winstorm"): ["Daewoo Winstorm", "Chevrolet Captiva"],
    ("daewoo", "novus"): ["Tata Daewoo Novus"],
    ("ford", "f350"): ["Ford F-350"],
    ("mazda", "cx7"): ["Mazda CX-7"],
    ("mazda", "tribute"): ["Mazda Tribute"],
    ("peugeot", "rcz"): ["Peugeot RCZ"],
    ("peugeot", "605"): ["Peugeot 605"],
    ("renault", "megane"): ["Renault Mégane"],
    ("citroen", "ds3"): ["DS 3", "Citroën DS3"],
    ("maserati", "granturismo"): ["Maserati GranTurismo"],
    ("maserati", "mc20"): ["Maserati MC20"],
    ("ferrari", "sf90 stradale"): ["Ferrari SF90 Stradale"],
    ("aston martin", "rapide"): ["Aston Martin Rapide"],
    ("infiniti", "g37"): ["Infiniti G37"],
    ("lexus", "lc"): ["Lexus LC"],
    ("lexus", "rc"): ["Lexus RC"],
    ("jeep", "grand cherokee"): ["Jeep Grand Cherokee"],
    ("bmw", "m5"): ["BMW M5"],
    ("hummer", "h2"): ["Hummer H2"],
    ("pontiac", "solstice"): ["Pontiac Solstice"],
    ("dodge", "caravan"): ["Dodge Grand Caravan", "Dodge Caravan"],
    ("toyota", "starlet"): ["Toyota Starlet"],
    ("chevrolet", "express"): ["Chevrolet Express"],
    ("proton", "wira"): ["Proton Wira"],
    ("daihatsu", "feroza"): ["Daihatsu Feroza"],
    ("samsung", "sm5"): ["Renault Samsung SM5"],
    ("lifan", "320"): ["Lifan 320"],
    ("changan", "cx20"): ["Changan CX20"],
    # Dòng xe cũ đã bổ sung hint trước đó
    ("tobe", "mcar"): ["Geely LC", "Tobe M'car"],
    ("baic", "beijing x7"): ["Beijing X7"],
    ("mitsubishi", "jolie"): ["Mitsubishi Freeca"],
    ("daewoo", "karando"): ["Daewoo Korando"],
    ("suzuki", "balenno"): ["Suzuki Baleno (WB)", "Suzuki Baleno (SY)", "Suzuki Baleno (EW)", "Suzuki Baleno"],
    ("toyota", "solara"): ["Toyota Camry Solara (second generation)", "Toyota Camry Solara (first generation)", "Toyota Camry Solara"],
    ("dongben", "db x30"): ["Jinbei Haise X30", "SRM X30", "Shineray X30", "Jinbei X30"],
    ("ford", "acononline"): ["Ford E-Series (fourth generation)", "Ford Econoline"],
    # Thay thế các ảnh đời > 2022 trong CREDITS.csv bằng ảnh đời <= 2022
    ("honda", "prelude"): ["Honda Prelude (fifth generation)", "Honda Prelude"],
    ("ford", "explorer"): ["Ford Explorer (sixth generation)", "Ford Explorer (fifth generation)"],
    ("toyota", "innova"): ["Toyota Innova (AN140)", "Toyota Innova (AN40)", "Toyota Kijang Innova"],
    ("mercedes-benz", "e"): ["Mercedes-Benz W213 sedans", "Mercedes-Benz W212 sedans", "Mercedes-Benz W213"],
    ("volkswagen", "passat"): ["Volkswagen Passat B8 sedans", "Volkswagen Passat B8"],
    ("peugeot", "3008"): ["Peugeot 3008 B"],
    ("peugeot", "5008"): ["Peugeot 5008 B"],
    ("mitsubishi", "grandis"): ["Mitsubishi Grandis"],
    ("mitsubishi", "colt"): ["Mitsubishi Colt (2002)", "Mitsubishi Colt CZ3", "Mitsubishi Colt (1996)"],
    ("mitsubishi", "xpander"): ["Mitsubishi Xpander"],
    ("audi", "q3"): ["Audi Q3 F3", "Audi Q3 8U"],
    ("audi", "s5"): ["Audi S5 B9", "Audi S5 B8"],
    ("kia", "sorento"): ["Kia Sorento (UM)", "Kia Sorento (MQ4)"],
    ("kia", "carens"): ["Kia Carens (RP)", "Kia Carens (UN)"],
    ("hyundai", "i10"): ["Hyundai i10 (IA)", "Hyundai i10 (AC3)"],
    ("hyundai", "solati"): ["Hyundai H350"],
    ("mazda", "bt50"): ["Mazda BT-50 (second generation)", "Mazda BT-50 (first generation)"],
    ("fiat", "ducato"): ["Fiat Ducato (2014)", "Fiat Ducato (2006)", "Fiat Ducato"],
    ("ford", "tourneo"): ["Ford Tourneo Custom (first generation)", "Ford Tourneo Connect"],
    ("ford", "transit"): ["Ford Transit Mk8", "Ford Transit Custom (first generation)"],
    ("mercedes-benz", "glb"): ["Mercedes-Benz X247"],
    ("volvo", "xc90"): ["Volvo XC90 (SPA)", "Volvo XC90"],
    ("nissan", "juke"): ["Nissan Juke (F15)", "Nissan Juke (F16)"],
    ("nissan", "pathfinder"): ["Nissan Pathfinder (R52)", "Nissan Pathfinder (R51)"],
    ("jaguar", "f type"): ["Jaguar F-Type"],
    ("baic", "x55"): ["Senova X55"],
    ("mitsubishi", "outlander"): ["Mitsubishi Outlander (third generation)", "Mitsubishi Outlander (second generation)"],
}

# Giấy phép tự do cho phép dùng kèm ghi công. Loại NC (phi thương mại) và ND (không chỉnh sửa).
LICENSE_OK = re.compile(r"^(CC[ -]BY(?:[ -]SA)?[ -]\d(?:\.\d)?(?:[ -][A-Za-z]{2,3})?|CC0(?:[ -]1\.0)?|Public domain|PD[- ].*)$", re.I)
LICENSE_BAD = re.compile(r"\b(NC|ND)\b", re.I)
BAD_WORDS = re.compile(
    r"\b(interior|engine|dashboard|cockpit|logo|badge|emblem|wheel|rim|headlight|taillight|tail light|detail|seat|steering|trunk|boot|"
    r"sketch|drawing|illustration|render|crash|accident|wreck|burnt|toy|model car|scale model|diecast|lego|poster|brochure|advertis|"
    r"sign|plate|key|remote|gearbox|speedometer|odometer|chassis|undercarriage|taxi|taxicab|police|ambulance|ambulans|fire|"
    r"abandoned|abondoned|disposed|sweeper|garbage|motorhome|generator|tranzam|"
    r"handle|door handle|frost|frosty|frozen|ice|icy|snow flake|mirror|grille|grill|bumper|lamp|hood|bonnet|antenna|fuel cap|"
    r"window|windscreen|windshield|roof rack|sticker|close-up|closeup|macro|part|parts|spoiler|exhaust|tyre|tire|pedal|lever|knob|button|display|screen|badge|"
    r"motorcycle|motorbike|bike|rally|racing|race|dtm|wrc|concept|prototype|limousine|jujutsu|anime|itasha|ustv|"
    r"sales|chart|graph|diagram|replica|tagfahrleuchte|scheinwerfer|boulevard|fleche)\b|서울모터쇼", re.I)

BAD_DESC = re.compile(
    r"\b(interior|engine|dashboard|cockpit|wheel|rim|headlight|taillight|tail light|seat|steering|handle|frost|frozen|"
    r"motorcycle|motorbike|rally|racing|race car|dtm|wrc|concept car|prototype|close-up|closeup|macro)\b", re.I)

POST_2025_MODEL = re.compile(
    r"\b(?:IAA|EMS|Auto\s*Z[üu]rich|Automesse|Autofr[üu]hling|AMA\s+Marbach)\b[^\n]*?\b202[6-9]\b"
    r"|\bIoniq\s*3\b"
    r"|(?:File:\s*|\bModel\s+|\bMY)202[6-9]\b"
    r"|\b202[6-9]\s+(?:Model|Facelift|Hybrid|EV|N\s*Line)\b"
    r"|\(\s*(?:MY)?202[6-9]\s*\)",
    re.I,
)
POST_2025_CATS = re.compile(r"\b202[6-9]\s+introductions\b|\bintroduced in 202[6-9]\b", re.I)


def is_post_max_year_model(title: str, cats: str = "") -> bool:
    """Loại ảnh mẫu xe đời sau năm 2025 (> 2025); vẫn giữ ảnh xe đời <= 2025 dù chụp vào 2026+."""
    if POST_2025_MODEL.search(title) or POST_2025_CATS.search(cats):
        return True
    # Bỏ qua ngày chụp dạng YYYY-MM-DD, DD-MM-YYYY, DD.MM.YYYY khi kiểm tra năm trong tiêu đề
    cleaned = re.sub(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}\b", " ", title)
    yrs = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", cleaned)]
    has_old = any(y <= MAX_MODEL_YEAR for y in yrs)
    has_new = any(y > MAX_MODEL_YEAR for y in yrs)
    return has_new and not has_old


def slug(s: str) -> str:
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-")


def tokens(s: str) -> List[str]:
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return [x for x in re.split(r"[^a-z0-9]+", t) if x]


def display_name(brand: str, model: str) -> str:
    """'mercedes-benz','c' -> 'Mercedes-Benz C'; dùng cho truy vấn tìm kiếm."""
    b = "-".join(p.capitalize() for p in brand.split("-"))
    return f"{b} {model.upper() if len(model) <= 3 else model.title()}"


def build_query(brand: str, model: str) -> str:
    return f"{display_name(brand, model)} filetype:bitmap"


def strip_html(v: Any) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", str(v or "")))).strip()


def license_ok(short: str) -> bool:
    short = (short or "").strip()
    return bool(short) and bool(LICENSE_OK.match(short)) and not LICENSE_BAD.search(short)


def meta(info: Dict[str, Any], key: str) -> str:
    return strip_html((info.get("extmetadata") or {}).get(key, {}).get("value", ""))


def candidate_ok(
    page: Dict[str, Any],
    brand: str,
    model: str,
    from_category: bool = False,
    cat_tokens: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Trả thông tin ảnh nếu đạt mọi bộ lọc, ngược lại None."""
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    if info.get("mime") not in ("image/jpeg", "image/png"):
        return None
    w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    if w < MIN_WIDTH or h <= 0 or not ((1.0 if RELAXED else ASPECT_RANGE[0]) <= w / h <= (2.8 if RELAXED else ASPECT_RANGE[1])):
        return None
    lic = meta(info, "LicenseShortName")
    if not license_ok(lic):
        return None
    title = str(page.get("title", ""))
    cats = meta(info, "Categories")
    desc = meta(info, "ImageDescription")
    if from_category:
        # Yêu cầu tên file chứa ít nhất một từ khóa thực của hãng/dòng/danh mục (tránh ảnh phố/sự kiện lạc vào category)
        title_toks = set(tokens(title))
        expected = {t for t in (tokens(brand) + tokens(model) + (cat_tokens or [])) if len(t) >= 2}
        if expected and not (title_toks & expected):
            return None
    else:
        # Tên hãng và dòng phải đứng liền nhau (vd "mazda 323", "mazda2"), không khớp rời rạc ở chỗ khác trong tiêu đề.
        sep = r"[\s\-]*"
        pat = r"\b" + sep.join(re.escape(t) for t in tokens(brand) + tokens(model)) + r"\b"
        norm = " ".join(tokens(title)) + " | " + " ".join(tokens(cats))
        if RELAXED:   # chỉ cần có đủ các từ của hãng và dòng trong tiêu đề hoặc danh mục
            if not all(t in set(tokens(title + " " + cats)) or t in norm.replace(" ", "") for t in tokens(brand) + tokens(model)):
                return None
        elif not re.search(pat, norm):
            return None
    if BAD_WORDS.search(title + " " + cats):
        return None
    if is_post_max_year_model(title, cats):
        return None
    if not RELAXED and BAD_DESC.search(desc):   # mô tả ảnh cũng cho biết ảnh chụp chi tiết, xe đua hay xe trưng bày ý tưởng
        return None
    thumb = info.get("thumburl") or info.get("url")
    if not thumb:
        return None
    return {
        "title": title, "thumb_url": thumb, "mime": info["mime"], "author": meta(info, "Artist") or "Không rõ tác giả",
        "license": lic, "license_url": meta(info, "LicenseUrl"), "source_url": info.get("descriptionurl", ""),
        "rank": int(page.get("index", 9999)), "desc": desc,
    }


def pick_candidate(api_json: Dict[str, Any], brand: str, model: str) -> Optional[Dict[str, Any]]:
    pages = list(((api_json or {}).get("query") or {}).get("pages", {}).values())
    pages.sort(key=lambda p: int(p.get("index", 9999)))
    for p in pages:
        c = candidate_ok(p, brand, model)
        if c:
            return c
    return None


# ---------------- mạng (tách riêng để kiểm thử bằng phản hồi giả) ----------------
def fetch(url: str, retries: int = 4, timeout: int = 40) -> bytes:
    last: Optional[Exception] = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                break
            if e.code == 429:
                ra = e.headers.get("Retry-After") if e.headers else None
                wait = min(30, max(5 * (k + 1), int(ra) if ra and ra.isdigit() else 0))
                time.sleep(wait)
                continue
        except Exception as e:  # lỗi mạng tạm thời
            last = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"Không tải được {url}: {last}")


def _search_one(query: str, retries: int = 4) -> Dict[str, Any]:
    q = {"action": "query", "format": "json", "generator": "search", "gsrnamespace": "6", "gsrsearch": query,
         "gsrlimit": "50" if RELAXED else "20", "prop": "imageinfo", "iiprop": "url|mime|size|extmetadata", "iiurlwidth": str(THUMB_WIDTH),
         "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl|ImageDescription|Categories"}
    url = API + "?" + urllib.parse.urlencode(q)
    for k in range(retries):
        data = json.loads(fetch(url).decode("utf-8"))
        err = data.get("error")
        if not err:
            return data
        if k + 1 < retries and err.get("code") in ("cirrussearch-too-busy-error", "ratelimited", "maxlag", "readonly"):
            time.sleep(4 * (k + 1))
            continue
        raise RuntimeError(f"Wikimedia API error ({err.get('code')}): {err.get('info')}")
    return {}


def search(brand: str, model: str) -> Dict[str, Any]:
    res = _search_one(build_query(brand, model))
    if len(model) <= 3 or model.isdigit():
        # Tên dòng ngắn thường được viết liền trên Wikimedia ("Mazda2", "BMW X5"), tìm thêm cách viết liền.
        time.sleep(1.0)
        extra = _search_one(f"{display_name(brand, model).replace(' ', '')} filetype:bitmap")
        pages = ((res.get("query") or {}).setdefault("pages", {}))
        for k, pg in (((extra or {}).get("query") or {}).get("pages", {})).items():
            pg = dict(pg)
            pg["index"] = int(pg.get("index", 0)) + 100
            pages.setdefault(f"x{k}", pg)
    return res


# ---------------- dữ liệu ra ----------------
def read_credits(path: Path) -> Dict[tuple, Dict[str, str]]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["brand"], r["model"]): r for r in csv.DictReader(f)}


def write_credits(path: Path, rows: Dict[tuple, Dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CREDIT_FIELDS)
        w.writeheader()
        for k in sorted(rows):
            w.writerow({c: rows[k].get(c, "") for c in CREDIT_FIELDS})


def write_review(out_dir: Path, rows: Dict[tuple, Dict[str, str]]) -> None:
    cards = []
    for (b, m), r in sorted(rows.items()):
        if not (out_dir / r["file"]).exists():
            continue
        cards.append(
            f'<figure><img src="{html.escape(r["file"])}" loading="lazy" alt=""><figcaption><b>{html.escape(b)} / {html.escape(m)}</b><br>'
            f'{html.escape(r["title"])}<br>Tác giả: {html.escape(r["author"])} · {html.escape(r["license"])}<br>'
            f'<a href="{html.escape(r["source_url"])}" target="_blank" rel="noreferrer">Trang ảnh</a> · '
            f'<code>python scripts/fetch_car_images.py --drop {html.escape(b)}/{html.escape(m)}</code></figcaption></figure>')
    (out_dir / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Duyệt ảnh minh họa</title>'
        "<style>body{font:14px system-ui;margin:24px;background:#f6f7f9}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px}"
        "figure{margin:0;background:#fff;border:1px solid #dde;border-radius:8px;overflow:hidden}img{width:100%;aspect-ratio:3/2;object-fit:cover;display:block}"
        "figcaption{padding:10px;line-height:1.5}code{font-size:12px;word-break:break-all}</style>"
        "<h1>Duyệt ảnh minh họa dòng xe</h1><p>Ảnh nào <b>không đúng dòng xe</b> thì chạy lệnh --drop bên dưới ảnh đó.</p>"
        f"<main>{''.join(cards)}</main>", encoding="utf-8")


def top_models(clean_csv: Path, top: int, min_listings: int) -> List[tuple]:
    import pandas as pd
    d = pd.read_csv(clean_csv, usecols=["brand", "model"], low_memory=False).dropna()
    d["brand"] = d["brand"].astype(str).str.lower().str.strip()
    d["model"] = d["model"].astype(str).str.lower().str.strip()
    c = d.value_counts().reset_index(name="n")
    c = c[
        (c["n"] >= min_listings)
        & (~c["brand"].isin({"other", "khac", "khác"}))
        & (~c["model"].isin({"other", "khac", "khác"}))
        & ~((c["brand"] == "hyundai") & (c["model"] == "3"))
    ].head(top)
    return [(r.brand, r.model) for r in c.itertuples()]


def add_manual(args: argparse.Namespace, rows: Dict[tuple, Dict[str, str]], out: Path, cred_path: Path, fetch_fn,
               target: Optional[str] = None, url: Optional[str] = None, author: Optional[str] = None,
               license_: Optional[str] = None) -> Dict[str, int]:
    """Thêm ảnh do người dùng tự chọn bằng đường dẫn ảnh (không qua Wikimedia). Giấy phép do người thêm tự chịu trách nhiệm."""
    brand, _, model = (target or args.add).lower().partition("/")
    url = (url or args.url or "").strip()
    author = author if author is not None else getattr(args, "author", None)
    license_ = license_ if license_ is not None else getattr(args, "license", None)
    if not brand or not model or not re.match(r"^https://", url, re.I):
        print("Cần --add hãng/dòng và --url bắt đầu bằng https://")
        return {"error": 1}
    data = fetch_fn(url)
    if not data or len(data) > args.max_bytes * 4:
        print(f"Ảnh rỗng hoặc quá lớn ({len(data) if data else 0} byte, tối đa {args.max_bytes * 4})")
        return {"error": 1}
    if data[:3] == b"\xff\xd8\xff":
        ext = ".jpg"
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        ext = ".png"
    else:
        print("Đường dẫn này không phải file ảnh JPEG hoặc PNG (có thể là trang web, hãy dùng 'Sao chép địa chỉ hình ảnh').")
        return {"error": 1}
    rel = f"{slug(brand)}/{slug(model)}{ext}"
    (out / slug(brand)).mkdir(parents=True, exist_ok=True)
    (out / rel).write_bytes(data)
    rows[(brand, model)] = {"brand": brand, "model": model, "file": rel, "title": urllib.parse.unquote(url.rsplit("/", 1)[-1])[:120],
                            "author": author or "", "license": license_ or "Chưa xác minh (ảnh do nhóm tự thêm)",
                            "license_url": "", "source_url": url}
    write_credits(cred_path, rows)
    write_review(out, rows)
    print(f"  + {brand}/{model}: đã thêm từ {url}")
    return {"ok": 1}


def read_manual_urls(path: Path) -> Dict[tuple, Dict[str, str]]:
    """Đọc danh sách link ảnh dự phòng: cột model (hãng/dòng), url, author, license. Chỉ dùng khi Wikimedia không có ảnh."""
    if not path.exists():
        return {}
    out: Dict[tuple, Dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            b, _, m = (r.get("model") or "").strip().lower().partition("/")
            if b and m and (r.get("url") or "").strip():
                out[(b, m)] = {k: (v or "").strip() for k, v in r.items()}
    return out


def search_category(cat_title: str, limit: int = 30) -> Dict[str, Any]:
    """Lấy danh sách file trong một Category trên Wikimedia Commons (không qua CirrusSearch)."""
    title = cat_title if cat_title.startswith("Category:") else f"Category:{cat_title}"
    q = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": title,
         "gcmtype": "file", "gcmlimit": str(limit), "gcmsort": "timestamp", "gcmdir": "desc", "prop": "imageinfo",
         "iiprop": "url|mime|size|extmetadata", "iiurlwidth": str(THUMB_WIDTH),
         "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl|ImageDescription|Categories"}
    return json.loads(fetch(API + "?" + urllib.parse.urlencode(q)).decode("utf-8"))


def _category_subcats(cat_title: str, limit: int = 10) -> List[str]:
    title = cat_title if cat_title.startswith("Category:") else f"Category:{cat_title}"
    q = {"action": "query", "format": "json", "list": "categorymembers", "cmtitle": title,
         "cmtype": "subcat", "cmlimit": str(limit)}
    data = json.loads(fetch(API + "?" + urllib.parse.urlencode(q)).decode("utf-8"))
    out = []
    for item in (data.get("query") or {}).get("categorymembers") or []:
        t = str(item.get("title", ""))
        # Tránh chuyên mục đời > 2025 hoặc nội thất/chi tiết
        if t and not is_post_max_year_model(t) and not BAD_WORDS.search(t):
            out.append(t)
    return out


def _category_score(title: str, brand: str, model: str, cat_tokens: Optional[List[str]] = None) -> int:
    """Chấm điểm ưu tiên ảnh ngoại thất rõ tên hãng + dòng, góc trước và đời 2010–2025."""
    tt = set(tokens(title))
    bt = set(tokens(brand))
    mt = set(tokens(model)) | ({t for t in (cat_tokens or []) if len(t) >= 2} - bt)
    score = 0
    if (tt & bt) and (tt & mt):
        score += 4
    elif tt & (bt | mt):
        score += 1
    if "front" in tt or "quarter" in tt:
        score += 2
    yrs = [int(y) for y in re.findall(r"\b(19\d\d|20[0-2]\d)\b", title)]
    if any(2010 <= y <= MAX_MODEL_YEAR for y in yrs):
        score += 2
    if yrs and max(yrs) < 2000:
        score -= 3
    if "rear" in tt or "behind" in tt:
        score -= 2
    if re.match(r"^File:\s*['(0]", title) or re.match(r"^File:\s*\d{2}\s", title):
        score -= 4
    if re.search(r"\b(motor\s*show|motorshow|auto\s*show|salon)\b", title, re.I):
        score -= 3
    return score


def pick_from_category_hints(
    brand: str,
    model: str,
    delay: float = 1.5,
    sleep=time.sleep,
    cats: Optional[List[str]] = None,
    recurse_subcats: bool = True,
) -> Optional[Dict[str, Any]]:
    for cat in (cats if cats is not None else CATEGORY_HINTS.get((brand, model), [])):
        ctoks = [t for t in tokens(cat) if t not in {"first", "second", "third", "fourth", "fifth", "sixth", "generation", "sedans", "sedan"}]
        res = search_category(cat)
        pages = list(((res or {}).get("query") or {}).get("pages", {}).values())
        cands = [c for p in pages if (c := candidate_ok(p, brand, model, from_category=True, cat_tokens=ctoks))]
        if cands:
            cands.sort(key=lambda c: ("thumbnail_unscaled" in c["thumb_url"], -_category_score(c["title"], brand, model, ctoks), c["title"]))
            return cands[0]
        if not recurse_subcats:
            continue
        sleep(delay)
        for sub in _category_subcats(cat)[:5]:
            sleep(delay)
            res2 = search_category(sub)
            pages2 = list(((res2 or {}).get("query") or {}).get("pages", {}).values())
            cands2 = [c for p in pages2 if (c := candidate_ok(p, brand, model, from_category=True, cat_tokens=ctoks))]
            if cands2:
                cands2.sort(key=lambda c: ("thumbnail_unscaled" in c["thumb_url"], -_category_score(c["title"], brand, model, ctoks), c["title"]))
                return cands2[0]
    return None


def try_wikimedia(brand: str, model: str, args, rows, out: Path, cred_path: Path, fetch_fn, search_fn, sleep=time.sleep) -> bool:
    """Tìm ảnh giấy phép tự do trên Wikimedia. Trả True nếu đã lưu được ảnh."""
    cand = None
    delay = getattr(args, "delay", 1.0)
    if search_fn is search:
        if (brand, model) in CATEGORY_HINTS:
            cand = pick_from_category_hints(brand, model, delay=max(delay, 1.0), sleep=sleep)
        else:
            cand = pick_from_category_hints(brand, model, delay=max(delay, 1.0), sleep=sleep,
                                            cats=[display_name(brand, model)], recurse_subcats=False)
    if not cand:
        alias_pairs = QUERY_ALIASES.get((brand, model), [(brand, model)])
        for idx, (qb, qm) in enumerate(alias_pairs):
            if idx > 0:
                sleep(delay)
            cand = pick_candidate(search_fn(qb, qm), qb, qm)
            if cand:
                break
    if not cand:
        return False
    data = fetch_fn(cand["thumb_url"])
    if not data or len(data) > args.max_bytes:
        raise RuntimeError(f"ảnh rỗng hoặc quá lớn ({len(data) if data else 0} byte)")
    ext = ".png" if cand["mime"] == "image/png" else ".jpg"
    rel = f"{slug(brand)}/{slug(model)}{ext}"
    (out / slug(brand)).mkdir(parents=True, exist_ok=True)
    (out / rel).write_bytes(data)
    rows[(brand, model)] = {"brand": brand, "model": model, "file": rel, "title": cand["title"], "author": cand["author"],
                            "license": cand["license"], "license_url": cand["license_url"], "source_url": cand["source_url"]}
    write_credits(cred_path, rows)          # ghi dần để chạy lại được nếu bị ngắt
    print(f"  + {brand}/{model}: {cand['title']} ({cand['license']}) [Wikimedia]")
    return True


def run(args: argparse.Namespace, fetch_fn=None, search_fn=None, sleep=time.sleep) -> Dict[str, int]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cred_path = out / "CREDITS.csv"
    rows = read_credits(cred_path)
    fetch_fn = fetch_fn or fetch
    search_fn = search_fn or search

    if args.drop:
        b, _, m = args.drop.partition("/")
        r = rows.pop((b.lower(), m.lower()), None)
        if r and (out / r["file"]).exists():
            (out / r["file"]).unlink()
        write_credits(cred_path, rows)
        write_review(out, rows)
        print("Đã xóa" if r else "Không có dòng này trong CREDITS.csv", f"{b}/{m}")
        return {"dropped": int(bool(r))}

    if getattr(args, "add", None):
        b, _, m = args.add.lower().partition("/")
        if not getattr(args, "force_url", False):
            try:
                if try_wikimedia(b, m, args, rows, out, cred_path, fetch_fn, search_fn, sleep=sleep):
                    write_review(out, rows)
                    return {"ok": 1}
            except Exception as e:
                print(f"  ! Wikimedia lỗi ({e}), chuyển sang link ảnh")
            print(f"  Wikimedia không có ảnh đạt bộ lọc cho {b}/{m} → dùng link ảnh bạn đưa")
        return add_manual(args, rows, out, cred_path, fetch_fn)

    pairs = [tuple(x.lower().split("/", 1)) for x in args.only] if args.only else top_models(Path(args.clean), args.top, args.min_listings)
    stats = {"ok": 0, "skipped": 0, "not_found": 0, "error": 0}
    manual = read_manual_urls(Path(args.manual_file) if getattr(args, "manual_file", None) else out / "manual_urls.csv")
    for brand, model in pairs:
        key = (brand, model)
        if key in rows and (out / rows[key]["file"]).exists() and not args.refresh:
            stats["skipped"] += 1
            continue
        if args.dry_run:
            print(build_query(brand, model))
            continue
        try:
            if try_wikimedia(brand, model, args, rows, out, cred_path, fetch_fn, search_fn, sleep=sleep):
                stats["ok"] += 1
            elif key in manual:                      # chỉ khi Wikimedia không có ảnh đạt bộ lọc
                mu = manual[key]
                r = add_manual(args, rows, out, cred_path, fetch_fn, target=f"{brand}/{model}", url=mu["url"],
                               author=mu.get("author"), license_=mu.get("license"))
                stats["ok" if r.get("ok") else "error"] += 1
            else:
                print(f"  - {brand}/{model}: không có ảnh đạt bộ lọc")
                stats["not_found"] += 1
        except Exception as e:
            print(f"  ! {brand}/{model}: {e}")
            stats["error"] += 1
        sleep(args.delay)
    if args.dry_run:
        print("Chạy thử (--dry-run): chưa tải gì.")
    else:
        write_review(out, rows)
        print(f"Xong: {stats}. Mở {out / 'review.html'} để kiểm tra bằng mắt.")
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", default=str(ROOT / "Data" / "processed" / "clean.csv"))
    ap.add_argument("--out", default=str(ROOT / "Data" / "images"))
    ap.add_argument("--top", type=int, default=120, help="số dòng xe nhiều tin nhất")
    ap.add_argument("--min-listings", type=int, default=30)
    ap.add_argument("--only", nargs="*", help="chỉ các dòng dạng hãng/dòng, ví dụ toyota/vios")
    ap.add_argument("--delay", type=float, default=1.0, help="giây nghỉ giữa các yêu cầu")
    ap.add_argument("--max-bytes", type=int, default=800_000)
    ap.add_argument("--relaxed", action="store_true", help="nới lỏng bộ lọc (tên liền kề, mô tả, tỷ lệ, 50 kết quả); PHẢI xem lại review.html")
    ap.add_argument("--add", help="thêm ảnh tự chọn cho một dòng xe: hãng/dòng (dùng cùng --url)")
    ap.add_argument("--url", help="địa chỉ https của file ảnh (jpg/png) cho --add")
    ap.add_argument("--force-url", action="store_true", help="với --add: bỏ qua Wikimedia, dùng thẳng --url")
    ap.add_argument("--manual-file", help="CSV link ảnh dự phòng (cột model,url,author,license); mặc định Data/images/manual_urls.csv")
    ap.add_argument("--author", help="tác giả hoặc nguồn ảnh, ghi vào CREDITS.csv")
    ap.add_argument("--license", help="giấy phép ảnh, ghi vào CREDITS.csv")
    ap.add_argument("--refresh", action="store_true", help="tải lại cả dòng đã có ảnh")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--drop", help="xóa ảnh đã chọn sai, dạng hãng/dòng")
    args = ap.parse_args(argv)
    global RELAXED
    RELAXED = bool(args.relaxed)
    return 0 if run(args) is not None else 1


if __name__ == "__main__":
    sys.exit(main())
