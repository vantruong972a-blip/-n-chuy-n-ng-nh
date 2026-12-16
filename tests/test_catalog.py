import json
from pathlib import Path

import pytest

from car_catalog import PLACEHOLDER_MODELS, build_valuation_catalog, load_catalog

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_json_scope_2022_and_no_placeholders():
    cat = load_catalog()
    assert cat["max_year"] == 2022
    assert "other" in cat["empty_brands"]
    assert cat["brands"]["other"] == {}

    post_2022_forbidden = {
        "vf 3", "vf 5", "vf 6", "vf 7", "vf 9",
        "xforce", "innova cross", "yaris cross", "custin", "ev9",
        "purosangue", "fronx", "cyberster", "hornet",
    }
    for brand, models in cat["brands"].items():
        for m, variants in models.items():
            ml = m.lower().strip()
            assert ml not in PLACEHOLDER_MODELS, f"{brand} chứa dòng giả {m!r}"
            assert ml not in post_2022_forbidden, f"{brand} chứa dòng sau 2022 {m!r}"
            assert len(m) <= 60
            for v in variants:
                assert len(v) <= 60
                assert v.lower().strip() not in PLACEHOLDER_MODELS

    ref_path = ROOT / "models" / "reference_stats.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_brands = set(ref["categorical"]["brand"]["freq"].keys())
        assert ref_brands <= set(cat["brands"].keys())


def test_build_valuation_catalog_empty_brand_and_priority(tmp_path):
    custom_cat = tmp_path / "cat.json"
    custom_cat.write_text(json.dumps({
        "max_year": 2022,
        "empty_brands": ["other", "future_brand"],
        "brands": {
            "toyota": {"vios": ["e", "g", "gr-s"], "c-hr": ["1.8 hybrid"]},
            "other": {},
            "future_brand": {},
        },
    }), encoding="utf-8")
    ref = {
        "categorical": {"brand": {"freq": {"toyota": 0.7, "other": 0.2, "future_brand": 0.1}}},
        "brand_models": {"toyota": ["vios", "other"], "other": ["other"], "future_brand": []},
    }
    out = build_valuation_catalog(ref, clean_csv=None, catalog_path=custom_cat)
    assert out["max_year"] == 2022
    assert out["brand_models"]["other"] == []
    assert out["model_variants"]["other"] == {}
    assert out["brand_models"]["future_brand"] == []
    assert out["brand_models"]["toyota"] == ["vios", "c-hr"]
    assert out["model_variants"]["toyota"]["vios"] == ["e", "g", "gr-s"]
    assert out["model_variants"]["toyota"]["c-hr"] == ["1.8 hybrid"]


pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


def test_meta_exposes_valuation_catalog_and_predict_keeps_trained_models(trained):
    from app import main
    main._state["predictor"] = None
    c = TestClient(main.app)

    meta = c.get("/api/meta").json()
    assert meta["catalog_max_year"] == 2022
    vbm = meta["valuation_brand_models"]
    vmv = meta["valuation_model_variants"]
    assert isinstance(vbm, dict) and isinstance(vmv, dict)
    assert vbm.get("other") == []
    assert "vios" in vbm.get("toyota", [])
    assert "e" in vmv["toyota"]["vios"]

    # Dự đoán vẫn chạy trên mô hình đã train, kể cả dòng xe <= 2022 mới mở rộng trong danh mục
    r = c.post("/api/predict", json={"values": {"brand": "toyota", "model": "c-hr", "year": 2020}})
    assert r.status_code == 200 and r.json()["price"] > 0
