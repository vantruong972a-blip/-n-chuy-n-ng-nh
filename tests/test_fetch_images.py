"""Kiểm thử script tải ảnh bằng phản hồi GIẢ có cùng cấu trúc với API của Wikimedia Commons (không gọi mạng)."""
import argparse
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import fetch_car_images as F  # noqa: E402


def page(idx, title, w=2000, h=1200, lic="CC BY-SA 4.0", mime="image/jpeg", cats="Toyota Vios (XP150)", artist='<a href="x">Nguyen <b>An</b></a>'):
    return {"title": title, "index": idx, "imageinfo": [{
        "thumburl": f"https://upload.wikimedia.org/thumb/{idx}.jpg", "url": f"https://upload.wikimedia.org/{idx}.jpg",
        "descriptionurl": f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}", "mime": mime, "width": w, "height": h,
        "extmetadata": {"Artist": {"value": artist}, "LicenseShortName": {"value": lic},
                        "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0/"}, "Categories": {"value": cats}}}]}


def api(*pages):
    return {"query": {"pages": {str(i): p for i, p in enumerate(pages)}}}


def test_slug_query_and_tokens():
    assert F.slug("Vf E34") == "vf-e34" and F.slug("mercedes-benz") == "mercedes-benz"
    assert F.build_query("toyota", "vios") == "Toyota Vios filetype:bitmap"
    assert F.build_query("mercedes-benz", "c") == "Mercedes-Benz C filetype:bitmap"
    assert F.tokens("File:Toyota Vios 2019.jpg") == ["file", "toyota", "vios", "2019", "jpg"]


@pytest.mark.parametrize("lic,ok", [("CC BY-SA 4.0", True), ("CC BY 2.0", True), ("CC0", True), ("Public domain", True),
                                    ("CC BY-NC 4.0", False), ("CC BY-ND 2.0", False), ("CC BY-NC-SA 3.0", False),
                                    ("GFDL", False), ("", False), ("All rights reserved", False)])
def test_license_filter(lic, ok):
    assert F.license_ok(lic) is ok


def test_candidate_filters():
    good = page(1, "File:Toyota Vios 2019.jpg")
    assert F.candidate_ok(good, "toyota", "vios")["author"] == "Nguyen An"            # bỏ HTML trong tên tác giả
    assert F.candidate_ok(page(1, "File:Toyota Vios.jpg", lic="CC BY-NC 4.0"), "toyota", "vios") is None
    assert F.candidate_ok(page(1, "File:Toyota Vios.jpg", w=500, h=300), "toyota", "vios") is None       # quá nhỏ
    assert F.candidate_ok(page(1, "File:Toyota Vios.jpg", w=1000, h=1500), "toyota", "vios") is None     # ảnh dọc
    assert F.candidate_ok(page(1, "File:Toyota Vios.gif", mime="image/gif"), "toyota", "vios") is None
    assert F.candidate_ok(page(1, "File:Toyota Vios interior.jpg"), "toyota", "vios") is None            # nội thất
    assert F.candidate_ok(page(1, "File:Honda City 2019.jpg", cats="Honda City"), "toyota", "vios") is None  # sai hãng/dòng
    assert F.candidate_ok({"title": "x", "imageinfo": []}, "toyota", "vios") is None


def test_pick_prefers_search_rank_among_valid():
    data = api(page(3, "File:Toyota Vios C.jpg"), page(1, "File:Toyota Vios interior.jpg"), page(2, "File:Toyota Vios B.jpg"))
    assert F.pick_candidate(data, "toyota", "vios")["title"] == "File:Toyota Vios B.jpg"      # rank 1 bị loại (nội thất) -> rank 2
    assert F.pick_candidate(api(), "toyota", "vios") is None and F.pick_candidate({}, "toyota", "vios") is None


def _args(tmp_path, **kw):
    base = dict(clean=str(tmp_path / "clean.csv"), out=str(tmp_path / "img"), top=10, min_listings=1, only=["toyota/vios", "honda/city", "kia/seltos"],
                delay=0, max_bytes=800_000, refresh=False, dry_run=False, drop=None)
    base.update(kw)
    return argparse.Namespace(**base)


def _fake(calls):
    def s(brand, model):
        calls.append((brand, model))
        if (brand, model) == ("toyota", "vios"):
            return api(page(1, "File:Toyota Vios 2019.jpg"))
        if (brand, model) == ("kia", "seltos"):
            raise RuntimeError("mạng lỗi")
        return api()                              # honda/city: không có ảnh đạt lọc
    return s, (lambda url: b"\xff\xd8\xff\xe0JPEGDATA")


def test_run_end_to_end_resume_and_drop(tmp_path):
    calls = []
    s, fch = _fake(calls)
    st = F.run(_args(tmp_path), fetch_fn=fch, search_fn=s, sleep=lambda x: None)
    assert st == {"ok": 1, "skipped": 0, "not_found": 1, "error": 1}                      # lỗi một dòng không làm hỏng cả lượt
    out = tmp_path / "img"
    assert (out / "toyota" / "vios.jpg").read_bytes().startswith(b"\xff\xd8")
    rows = list(csv.DictReader(open(out / "CREDITS.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["author"] == "Nguyen An" and rows[0]["license"] == "CC BY-SA 4.0" and rows[0]["file"] == "toyota/vios.jpg"
    assert "Toyota Vios 2019" in (out / "review.html").read_text(encoding="utf-8") and "--drop toyota/vios" in (out / "review.html").read_text(encoding="utf-8")

    calls.clear()                                                                           # chạy lại: bỏ qua dòng đã có ảnh
    st = F.run(_args(tmp_path), fetch_fn=fch, search_fn=s, sleep=lambda x: None)
    assert st["skipped"] == 1 and ("toyota", "vios") not in calls

    # tích hợp: Recommender đọc đúng CREDITS.csv do script ghi
    import pandas as pd
    from recommend import Recommender
    rows = [dict(source="bonbanh", source_id=i, brand="toyota", model="vios", variant=None, body_type="sedan", year=2019, mileage_km=40000 + i,
                 engine_capacity=1.5, transmission="automatic", fuel_type="gasoline", drivetrain=None, seats=5, origin="domestic",
                 province=None, color=None, price=(480 + i) * 10**6, group_id=i) for i in range(3)]
    r = Recommender(pd.DataFrame(rows), images_dir=out)
    x = r.recommend({"brand": "toyota", "model": "vios"}, "rule_based", 1)["items"][0]
    assert x["image_url"].startswith("/car-images/toyota/vios.jpg?v=") and x["image_credit"]["license"] == "CC BY-SA 4.0"

    assert F.run(_args(tmp_path, drop="toyota/vios"))["dropped"] == 1                       # xóa ảnh chọn sai
    assert not (out / "toyota" / "vios.jpg").exists() and list(csv.DictReader(open(out / "CREDITS.csv", encoding="utf-8"))) == []


def test_dry_run_and_oversize(tmp_path):
    calls = []
    s, _ = _fake(calls)
    F.run(_args(tmp_path, dry_run=True), search_fn=s)
    assert calls == [] and not (tmp_path / "img" / "CREDITS.csv").exists()
    st = F.run(_args(tmp_path, only=["toyota/vios"], max_bytes=5), fetch_fn=lambda u: b"x" * 100, search_fn=s, sleep=lambda x: None)
    assert st["error"] == 1 and not (tmp_path / "img" / "toyota" / "vios.jpg").exists()      # ảnh quá lớn bị từ chối


def test_top_models_reads_clean_csv(tmp_path):
    import pandas as pd
    pd.DataFrame({"brand": ["Toyota"] * 5 + ["kia"] * 3 + ["honda"], "model": ["Vios"] * 5 + ["seltos"] * 3 + ["other"]}).to_csv(tmp_path / "c.csv", index=False)
    assert F.top_models(tmp_path / "c.csv", 5, 2) == [("toyota", "vios"), ("kia", "seltos")]


def test_add_manual_image_validates_and_records(tmp_path):
    import argparse
    import fetch_car_images as f

    jpeg = b"\xff\xd8\xff" + b"0" * 100
    none = lambda b, m: api()                                            # Wikimedia không có ảnh
    ns = argparse.Namespace(out=str(tmp_path), add="kia/rondo", url="https://example.com/a/Kia%20Rondo.jpg", author="Ai đó", license="CC BY 4.0",
                            drop=None, only=None, top=1, min_listings=1, clean="x", refresh=False, dry_run=False, max_bytes=800_000, delay=0)
    assert f.run(ns, fetch_fn=lambda u: jpeg, search_fn=none) == {"ok": 1}
    row = f.read_credits(tmp_path / "CREDITS.csv")[("kia", "rondo")]
    assert row["file"] == "kia/rondo.jpg" and row["license"] == "CC BY 4.0" and (tmp_path / "kia/rondo.jpg").exists()
    ns.url = "http://example.com/a.jpg"
    assert f.run(ns, fetch_fn=lambda u: jpeg, search_fn=none) == {"error": 1}          # chỉ nhận https
    ns.url = "https://example.com/page"
    assert f.run(ns, fetch_fn=lambda u: b"<html>", search_fn=none) == {"error": 1}      # không phải ảnh


def test_wikimedia_has_priority_over_manual_url(tmp_path):
    import argparse
    import fetch_car_images as f

    got = []
    def fch(u):
        got.append(u)
        return b"\xff\xd8\xff\xe0WIKI" if "upload" in u or "Vios" in u or "thumb" in u else b"\xff\xd8\xff\xe0MANUAL"
    def wiki(b, m):
        return api(page(1, "File:Toyota Vios 2019.jpg")) if (b, m) == ("toyota", "vios") else api()
    man = tmp_path / "manual.csv"
    man.write_text("model,url,author,license\ntoyota/vios,https://example.com/manual-vios.jpg,X,CC BY 4.0\n"
                   "kia/rondo,https://example.com/manual-rondo.jpg,Y,CC BY 4.0\n", encoding="utf-8")
    ns = argparse.Namespace(out=str(tmp_path / "img"), add=None, url=None, author=None, license=None, manual_file=str(man), clean="x", top=5, min_listings=1,
                            only=["toyota/vios", "kia/rondo"], drop=None, refresh=False, dry_run=False, max_bytes=800_000, delay=0)
    st = f.run(ns, fetch_fn=lambda u: b"\xff\xd8\xff\xe0" + (b"MANUAL" if "manual" in u else b"WIKI"), search_fn=wiki, sleep=lambda x: None)
    assert st["ok"] == 2
    rows = f.read_credits(tmp_path / "img" / "CREDITS.csv")
    assert rows[("toyota", "vios")]["author"] == "Nguyen An"                            # có ảnh Wikimedia -> bỏ qua link thủ công
    assert (tmp_path / "img/toyota/vios.jpg").read_bytes().endswith(b"WIKI")
    assert rows[("kia", "rondo")]["author"] == "Y" and (tmp_path / "img/kia/rondo.jpg").read_bytes().endswith(b"MANUAL")

    # --add: Wikimedia có ảnh thì không dùng --url, trừ khi --force-url
    ns2 = argparse.Namespace(out=str(tmp_path / "img2"), add="toyota/vios", url="https://example.com/manual-vios.jpg", author="X", license="CC BY 4.0",
                             drop=None, only=None, top=1, min_listings=1, clean="x", refresh=False, dry_run=False, max_bytes=800_000, delay=0)
    f.run(ns2, fetch_fn=lambda u: b"\xff\xd8\xff\xe0" + (b"MANUAL" if "manual" in u else b"WIKI"), search_fn=wiki)
    assert (tmp_path / "img2/toyota/vios.jpg").read_bytes().endswith(b"WIKI")
    ns2.force_url = True
    f.run(ns2, fetch_fn=lambda u: b"\xff\xd8\xff\xe0MANUAL", search_fn=wiki)
    assert (tmp_path / "img2/toyota/vios.jpg").read_bytes().endswith(b"MANUAL")


@pytest.mark.parametrize("title,cats,expected", [
    ("File:2026 Hyundai Ioniq 3 N Line (Europe) rear view.png", "", True),
    ("File:Future EV MY2026.jpg", "", True),
    ("File:Hyundai Ioniq 3.jpg", "2026 introductions", True),
    ("File:Toyota (Innova) Zenix 2.0 V 2023 (1).jpg", "", False),
    ("File:Mercedes-Benz W214 IAA 2023 1X7A0276.jpg", "", False),
    ("File:2024 Kia Sorento (MQ4) Ditzingen Mobil IMG 9803.jpg", "", False),
    ("File:Honda Prelude 2025.jpg", "", False),
    ("File:Toyota Vios 2019.jpg", "", False),
    ("File:2008 Land Rover LR2 SE, rear left, 08-05-2023.jpg", "", False),
    ("File:2017 Hyundai Elantra, Windsor, Ontario, 2025-07-01.jpg", "", False),
])
def test_is_post_max_year_model_filter(title, cats, expected):
    assert F.is_post_max_year_model(title, cats) is expected


def test_candidate_ok_rejects_post_2025():
    assert F.candidate_ok(page(1, "File:2026 Hyundai Ioniq 3.jpg", cats="2026 introductions"), "hyundai", "ioniq 3") is None
    assert F.candidate_ok(page(1, "File:Toyota Innova Zenix 2023.jpg", cats="Toyota Innova"), "toyota", "innova") is not None
    assert F.candidate_ok(page(1, "File:Toyota Innova 2019.jpg", cats="Toyota Innova"), "toyota", "innova") is not None


def test_query_aliases_fallback_saves_under_original_key(tmp_path):
    calls = []

    def search_fn(b, m):
        calls.append((b, m))
        if (b, m) == ("mitsubishi", "freeca"):
            return api(page(1, "File:Mitsubishi Freeca 2005.jpg", cats="Mitsubishi Freeca"))
        return api()

    st = F.run(
        _args(tmp_path, only=["mitsubishi/jolie"]),
        fetch_fn=lambda u: b"\xff\xd8\xff\xe0JPEGDATA",
        search_fn=search_fn,
        sleep=lambda x: None,
    )
    assert st["ok"] == 1
    assert ("mitsubishi", "jolie") in calls and ("mitsubishi", "freeca") in calls
    rows = F.read_credits(tmp_path / "img" / "CREDITS.csv")
    assert ("mitsubishi", "jolie") in rows and (tmp_path / "img" / "mitsubishi" / "jolie.jpg").is_file()


@pytest.mark.parametrize("bad_title", [
    "File:Dodge Caravan Taxicab.jpg",
    "File:Abondoned Hyundai H100.jpg",
    "File:Disposed Hyundai H100.jpg",
    "File:2012 Foton Aumark Street Sweeper.jpg",
    "File:Mitsubishi Fuso eCANTER Garbage Truck.jpg",
    "File:1989 Hino Ranger FD motorhome.jpg",
])
def test_candidate_ok_rejects_bad_subjects(bad_title):
    assert F.candidate_ok(page(1, bad_title, cats="Cars"), "dodge", "caravan", from_category=True, cat_tokens=["caravan", "hyundai", "foton", "fuso", "hino"]) is None


def test_category_score_and_scaled_thumb_preference(monkeypatch):
    modern = F._category_score("File:2022 Suzuki Carry front.jpg", "suzuki", "carry", ["suzuki", "carry"])
    antique = F._category_score("File:1964 Suzuki Carry rear.jpg", "suzuki", "carry", ["suzuki", "carry"])
    assert modern > antique

    unscaled = page(1, "File:2022 Vinfast VF8 front view.jpg", cats="VinFast VF 8")
    unscaled["imageinfo"][0]["thumburl"] = "https://upload.wikimedia.org/x?utm_content=thumbnail_unscaled"
    scaled = page(2, "File:Newone - deep ocean electric SUV VinFast VF 8 001.jpg", cats="VinFast VF 8")
    scaled["imageinfo"][0]["thumburl"] = "https://upload.wikimedia.org/y?utm_content=thumbnail"
    monkeypatch.setattr(F, "search_category", lambda cat, limit=30: api(unscaled, scaled))
    picked = F.pick_from_category_hints("vinfast", "vf8", cats=["VinFast VF 8"], recurse_subcats=False)
    assert picked is not None and picked["title"] == "File:Newone - deep ocean electric SUV VinFast VF 8 001.jpg"

