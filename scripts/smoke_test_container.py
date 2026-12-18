"""Kiểm tra trực tiếp container Docker vừa build (smoke test trước khi push/deploy).

Chạy:
  python scripts/smoke_test_container.py --base-url http://127.0.0.1:18000 --timeout 120
"""
import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple


Response = Tuple[int, Dict[str, str], bytes]


def default_request(method: str, url: str, payload: Optional[dict] = None, timeout: int = 15) -> Response:
    data = None
    headers = {"Accept": "application/json, text/html, image/*"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except urllib.error.HTTPError as e:
        hdrs = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
        return e.code, hdrs, e.read()


def wait_for_health(base: str, timeout: float, request_fn: Callable[..., Response], sleep_fn: Callable[[float], None]) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_err = "chưa phản hồi"
    while True:
        try:
            code, _, raw = request_fn("GET", f"{base}/health", None, 10)
            if code == 200:
                data = json.loads(raw.decode("utf-8"))
                models = set(data.get("models") or [])
                need = {"linear_regression", "random_forest", "xgboost"}
                if data.get("status") == "ok" and data.get("model_version") and need <= models:
                    return data
                last_err = f"health payload không đủ: {data}"
            else:
                last_err = f"HTTP {code}: {raw[:200]!r}"
        except Exception as e:
            last_err = str(e)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Container không sẵn sàng sau {timeout}s ({last_err})")
        sleep_fn(2.0)


def run_smoke_tests(
    base_url: str,
    timeout: float = 120.0,
    request_fn: Callable[..., Response] = default_request,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Chạy 7 bước smoke test trên container đang mở cổng tại `base_url`."""
    base = base_url.rstrip("/")

    # 1. Health warmup
    health = wait_for_health(base, timeout, request_fn, sleep_fn)
    print(f"[1/7] OK /health -> model_version={health['model_version']}, models={health['models']}")

    # 2. React SPA (/)
    code, hdrs, raw = request_fn("GET", f"{base}/", None, 10)
    html_text = raw.decode("utf-8", errors="replace")
    ctype = hdrs.get("content-type", "")
    assert code == 200 and "text/html" in ctype, f"GET / lỗi: {code}, {ctype}"
    assert '<div id="root"' in html_text and "/assets/" in html_text, "GET / chưa phục vụ bản build React SPA"
    print("[2/7] OK / -> đang phục vụ giao diện React SPA (/assets/)")

    # 3. Metadata (/api/meta)
    code, _, raw = request_fn("GET", f"{base}/api/meta", None, 10)
    assert code == 200, f"GET /api/meta lỗi HTTP {code}"
    meta = json.loads(raw.decode("utf-8"))
    assert meta.get("catalog_max_year") == 2025, f"catalog_max_year không phải 2025: {meta.get('catalog_max_year')}"
    assert meta.get("default_model") and meta.get("models") and meta.get("valuation_brand_models"), "GET /api/meta thiếu trường bắt buộc"
    print(f"[3/7] OK /api/meta -> catalog_max_year=2025, default_model={meta['default_model']}")

    # 4. Dự đoán hợp lệ (POST /api/predict)
    code, _, raw = request_fn(
        "POST",
        f"{base}/api/predict",
        {"values": {"brand": "toyota", "model": "vios", "year": 2022, "mileage_km": 35000}},
        15,
    )
    assert code == 200, f"POST /api/predict hợp lệ trả HTTP {code}: {raw[:200]!r}"
    pred = json.loads(raw.decode("utf-8"))
    price = float(pred.get("price", -1))
    assert math.isfinite(price) and price > 0, f"Giá dự đoán không hợp lệ: {price}"
    assert pred.get("prediction_id") and len(pred.get("all") or []) == 3, f"Thiếu prediction_id hoặc 3 mô hình: {pred}"
    print(f"[4/7] OK POST /api/predict -> price={price:,.0f} VND, prediction_id={pred['prediction_id']}")

    # 5. Kiểm tra từ chối đầu vào sai (HTTP 422)
    code, _, _ = request_fn("POST", f"{base}/api/predict", {"values": {"brand": "toyota", "model": "vios", "year": 1800}}, 15)
    assert code == 422, f"Đầu vào year=1800 phải trả 422, nhận {code}"
    print("[5/7] OK POST /api/predict (year=1800) -> HTTP 422")

    # 6. Gợi ý xe (Content-Based + KNN) & phục vụ ảnh xe
    img_url = None
    for method in ("content_based", "knn"):
        code, _, raw = request_fn("POST", f"{base}/api/recommend", {"year_from": 2023, "method": method, "limit": 3}, 15)
        assert code == 200, f"POST /api/recommend ({method}) lỗi HTTP {code}"
        rec = json.loads(raw.decode("utf-8"))
        items = rec.get("items") or []
        assert len(items) > 0, f"POST /api/recommend ({method}) trả rỗng"
        if img_url is None:
            img_url = next((it.get("image_url") for it in items if it.get("image_url")), None)
    assert img_url, "Không có image_url nào trong kết quả gợi ý 2023+"
    code, hdrs, raw = request_fn("GET", f"{base}{img_url}", None, 10)
    ctype = hdrs.get("content-type", "")
    assert code == 200 and ctype.startswith("image/") and len(raw) > 1000, f"GET {img_url} lỗi: {code}, {ctype}, {len(raw)}B"
    print(f"[6/7] OK /api/recommend (content_based + knn) & {img_url} ({len(raw)} bytes)")

    # 7. Giám sát (/api/monitoring)
    code, _, raw = request_fn("GET", f"{base}/api/monitoring", None, 10)
    assert code == 200, f"GET /api/monitoring lỗi HTTP {code}"
    mon = json.loads(raw.decode("utf-8"))
    assert mon.get("n_predictions", 0) >= 1 and mon.get("n_errors", 0) >= 1, f"Số liệu giám sát chưa tăng: {mon}"
    print(f"[7/7] OK /api/monitoring -> n_predictions={mon['n_predictions']}, n_errors={mon['n_errors']}")
    return {"health": health, "predict": pred, "monitoring": mon, "image_url": img_url}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:18000")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args(argv)
    try:
        run_smoke_tests(args.base_url, timeout=args.timeout)
        print("SMOKE TEST CONTAINER ĐẠT TẤT CẢ 7 BƯỚC.")
        return 0
    except Exception as e:
        print(f"SMOKE TEST THẤT BẠI: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
