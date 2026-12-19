"""Kiểm thử pipeline thu thập dữ liệu mới tự động (src/ingestion.py, API và ingest.yml)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
import data_sources  # noqa: E402
import ingestion  # noqa: E402
import preprocess  # noqa: E402


def _write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")


def test_ingest_from_logs_joins_and_is_idempotent(tmp_path):
    logs_dir = tmp_path / "logs"
    ing_dir = tmp_path / "ingested"
    _write_jsonl(logs_dir / "predictions.jsonl", [
        {"id": "p1", "inputs": {"brand": "Toyota", "model": "Vios", "year": 2021, "mileage_km": 30000, "transmission": "automatic", "fuel_type": "gasoline"}},
        {"id": "p2", "inputs": {"brand": "Kia", "model": "Seltos", "year": 2022, "mileage_km": 15000}},
    ])
    _write_jsonl(logs_dir / "feedback.jsonl", [
        {"id": "p1", "actual_price": 470_000_000},
        {"id": "p2", "actual_price": 500},  # giá không hợp lệ -> phải bị loại
    ])
    _write_jsonl(logs_dir / "contributions.jsonl", [
        {"id": "c1", "inputs": {"brand": "Mazda", "model": "CX-5", "year": 2023, "mileage_km": 12000, "province": "Hà Nội"}, "actual_price": 780_000_000},
        {"id": "c2", "inputs": {"brand": "Honda", "model": "City", "year": 1900}, "actual_price": 400_000_000},  # năm không hợp lệ -> phải bị loại
    ])

    r1 = ingestion.ingest_from_logs(logs_dir, ing_dir)
    by_src = {r["source"]: r for r in r1}
    assert by_src["user_feedback"]["status"] == "saved" and by_src["user_feedback"]["new_rows"] == 1
    assert by_src["user_feedback"]["validation"]["n_dropped"] == 1
    assert by_src["user_contribution"]["status"] == "saved" and by_src["user_contribution"]["new_rows"] == 1
    assert by_src["user_contribution"]["validation"]["n_dropped"] == 1

    manifest = ingestion.load_manifest(ing_dir)
    assert len(manifest["snapshots"]) == 2
    df_ing = data_sources.load_ingested(ing_dir)
    assert len(df_ing) == 2
    assert set(df_ing["source"]) == {"user_feedback", "user_contribution"}

    # Chạy lại cùng dữ liệu log -> không tạo bản ghi mới (idempotent)
    r2 = ingestion.ingest_from_logs(logs_dir, ing_dir)
    assert all(r["status"] == "no_new_rows" and r["new_rows"] == 0 for r in r2)
    assert len(ingestion.load_manifest(ing_dir)["snapshots"]) == 2


def test_ingest_from_feed_csv_and_json_api(tmp_path, monkeypatch):
    ing_dir = tmp_path / "ingested"
    csv_bytes = (
        "make,car_model,year,odometer_km,price_vnd,province\n"
        "Toyota,Vios,2022,25000,490000000,TP HCM\n"
        "Hyundai,Accent,2023,12000,480000000,ha-noi\n"
    ).encode("utf-8")

    csv_cfg = {
        "name": "open_csv",
        "kind": "csv_url",
        "url": "https://example.org/cars.csv",
        "column_map": {"make": "brand", "car_model": "model", "odometer_km": "mileage_km", "price_vnd": "price"},
        "license": "CC BY 4.0",
    }
    res_csv = ingestion.ingest_from_feed(csv_cfg, ing_dir, fetch_fn=lambda u, h: csv_bytes)
    assert res_csv["status"] == "saved" and res_csv["new_rows"] == 2

    # Gọi lại cùng CSV không tạo snapshot trùng
    res_csv2 = ingestion.ingest_from_feed(csv_cfg, ing_dir, fetch_fn=lambda u, h: csv_bytes)
    assert res_csv2["status"] == "no_new_rows" and res_csv2["new_rows"] == 0

    # JSON API kèm nested json_path và bearer token
    monkeypatch.setenv("TEST_PARTNER_TOKEN", "secret-tok")
    seen_headers = {}

    def fake_fetch(url, headers):
        seen_headers.update(headers)
        return json.dumps({
            "data": {
                "items": [
                    {"id": "api-1", "brand": "VinFast", "model": "VF 8", "year": 2024, "mileage_km": 8000, "price": 850_000_000, "body_type": "suv", "fuel_type": "electric"},
                ]
            }
        }).encode("utf-8")

    json_cfg = {
        "name": "partner_json",
        "kind": "json_api",
        "url": "https://api.example.org/listings",
        "json_path": "data.items",
        "auth_env": "TEST_PARTNER_TOKEN",
        "column_map": {"id": "source_id"},
    }
    res_json = ingestion.ingest_from_feed(json_cfg, ing_dir, fetch_fn=fake_fetch)
    assert res_json["status"] == "saved" and res_json["new_rows"] == 1
    assert seen_headers.get("Authorization") == "Bearer secret-tok"


def test_ingest_from_feed_rejects_insecure_url_and_bad_data(tmp_path):
    ing_dir = tmp_path / "ingested"
    with pytest.raises(ValueError, match="https://"):
        ingestion.ingest_from_feed({"name": "bad", "kind": "csv_url", "url": "http://example.org/a.csv"}, ing_dir, fetch_fn=lambda u, h: b"")

    corrupted_csv = (
        "brand,model,year,price\n"
        "Toyota,Vios,1800,500\n"
        "Kia,Morning,2099,0\n"
        "Honda,City,2022,500000000\n"
    ).encode("utf-8")
    with pytest.raises(ValueError, match="Cổng kiểm định"):
        ingestion.ingest_from_feed(
            {"name": "corrupt", "kind": "csv_url", "url": "https://example.org/bad.csv", "min_valid_ratio": 0.5},
            ing_dir,
            fetch_fn=lambda u, h: corrupted_csv,
        )


def test_load_ingested_and_fingerprint_integration(tmp_path, monkeypatch):
    ing_dir = tmp_path / "ingested"
    ing_dir.mkdir()
    monkeypatch.setattr(C, "INGESTED_DIR", ing_dir)
    fp_before = preprocess.data_fingerprint()

    snap = pd.DataFrame([{
        "source": "partner_api",
        "source_id": "p-999",
        "brand": "toyota",
        "model": "vios",
        "variant": "g",
        "body_type": "sedan",
        "year": 2023,
        "mileage_km": 15000.0,
        "engine_capacity": 1.5,
        "transmission": "automatic",
        "fuel_type": "gasoline",
        "drivetrain": "fwd",
        "seats": 5.0,
        "origin": "domestic",
        "province": "ha-noi",
        "color": "white",
        "price": 510_000_000.0,
        "ingested_at": "2026-12-19T00:00:00+00:00",
    }])
    snap.to_csv(ing_dir / "20261219_partner_api_abcd1234.csv", index=False)

    fp_after = preprocess.data_fingerprint()
    assert fp_after != fp_before

    loaded = data_sources.load_ingested()
    assert len(loaded) == 1 and loaded.iloc[0]["source_id"] == "p-999"

    all_df = data_sources.load_all()
    assert "partner_api" in set(all_df["source"])

    labeled, _, _, _ = preprocess.build_dataset(snap[data_sources.CANON_COLS])
    assert len(labeled) == 1 and labeled.iloc[0]["source"] == "partner_api"


def test_api_contribute_and_ingestion_endpoints(trained, monkeypatch, tmp_path):
    ing_dir = tmp_path / "ingested"
    logs_dir = tmp_path / "logs"
    monkeypatch.setattr(C, "INGESTED_DIR", ing_dir)
    monkeypatch.setattr(C, "LOGS", logs_dir)

    import app.main as main_mod
    main_mod._state["predictor"] = None
    client = TestClient(main_mod.app)

    r_ok = client.post("/api/contribute", json={
        "values": {"brand": "toyota", "model": "vios", "year": 2022, "mileage_km": 20000, "transmission": "automatic"},
        "actual_price": 495_000_000,
    })
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["status"] == "recorded" and body["contribution_id"]

    # Đầu vào sai bị từ chối bằng HTTP 422
    assert client.post("/api/contribute", json={"values": {"brand": "toyota", "model": "vios", "year": 1800}, "actual_price": 495_000_000}).status_code == 422
    assert client.post("/api/contribute", json={"values": {"brand": "toyota", "model": "vios", "year": 2022}, "actual_price": 1000}).status_code == 422

    r_info = client.get("/api/ingestion")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["pending_contributions"] == 1
    assert info["n_snapshots"] == 0


def test_ingest_workflow_yaml_structure():
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ingest.yml").read_text(encoding="utf-8"))
    triggers = wf.get("on") if "on" in wf else wf.get(True)
    assert "schedule" in triggers and "workflow_dispatch" in triggers
    run_cmds = "\n".join(s.get("run", "") for s in wf["jobs"]["ingest"]["steps"])
    assert "scripts/ingest_data.py" in run_cmds
    assert "tests/test_data_quality.py" in run_cmds
