"""Tải lại dữ liệu thật vào Data/raw/ từ các commit cố định và kiểm tra SHA-256.

Dùng khi Data/raw/ bị thiếu/hỏng hoặc khi cài trên máy mới mà không copy kèm dữ liệu:
    python scripts/download_data.py          # chỉ tải file thiếu/sai checksum
    python scripts/download_data.py --force  # tải lại tất cả
Nếu máy bạn chặn raw.githubusercontent.com, hãy tải các file thủ công (đường dẫn ghi trong Data/raw/SOURCES.md)
rồi đặt vào Data/raw/; script sẽ kiểm tra checksum.
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "d0ee2b5afae0b4bf008e59f46299309f5154cb9a"
BASE = f"https://raw.githubusercontent.com/Hyprnx/used-cars-prices-prediction/{COMMIT}/data"
COMMIT_2023 = "6431c44b5235d7222fc98506f8bd11fd916b21e0"
BASE_2023 = f"https://raw.githubusercontent.com/mquaan/Car_price_analysis/{COMMIT_2023}/data/data_original"
FILES = {  # tên file -> (URL tải đầy đủ, SHA-256)
    "bonbanh_used_cars.json": (f"{BASE}/bonbanh/bonbanh_used_cars.json",
                               "29ff9cafb98b2e7edc0289cb86b7ab24f59a73634b16356b677aef9a4d87d247"),
    "chotot_used_cars.csv": (f"{BASE}/chotot/chotot_used_cars.csv",
                             "a1ee7c380057d518d4101873f1d6fcae2bfbcc81ad21993536ee6167bbc135e0"),
    "bonbanh_2023_cars.csv": (f"{BASE_2023}/car_detail.csv",
                              "44c13afc5982f7abc51611fc56eeefd02df8e47f3224112f51b76514a7328f08"),
    "bonbanh_2023_sellers.csv": (f"{BASE_2023}/seller.csv",
                                 "5c960123ccbacfaf6398731b57135faedbe76619faf25cad07b58d0445e412cc"),
    "bonbanh_2025_apr.csv": ("https://raw.githubusercontent.com/thuonguyenvan/Predicting-used-car-prices-in-Vietnam/50dd93cdd0038bfc8fcd32a10642e916e5d423d5/rawdata.csv",
                             "43da092d6513fd6ebc4ba26a8a8927c21b8d8e82315eabc0fd51a9351759fa9e"),
    "bonbanh_2024_2025_cars.csv": ("https://raw.githubusercontent.com/nguyenanfms/bonbanh-car-price-analysis/e36ed6f52ad1635c4b5e906ebce6aecd65b639c8/data/bonbanh/bonbanh_raw.csv",
                                   "cd6ac9197249d25fe00e3ee87420f8fd0ebe4748543797fee7d2a03ac3214933"),
    "bonbanh_2025_dec.csv": ("https://raw.githubusercontent.com/Duong5326/MachineLearning/ffb9015d81ab8f1913f9e9a9e1ff3b7c4efd405e/data/processed/processed_car_data.csv",
                             "1ee1cf8595a310697a673580b46d34a07cf0bc8e3ddbd2f50d7014b0309f31e3"),
}
DEST = Path(__file__).resolve().parents[1] / "Data" / "raw"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (url, want) in FILES.items():
        p = DEST / name
        if p.exists() and sha256(p) == want and not a.force:
            print(f"OK       {name} (checksum khớp)")
            continue
        print(f"Tải      {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                p.write_bytes(r.read())
        except Exception as e:  # noqa: BLE001
            print(f"LỖI      không tải được {name}: {e}\n         Hãy tải thủ công về {p}", file=sys.stderr)
            ok = False
            continue
        got = sha256(p)
        print(("OK       " if got == want else "SAI CHECKSUM ") + f"{name} sha256={got[:16]}...")
        ok &= got == want
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
