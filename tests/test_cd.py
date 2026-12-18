"""Kiểm thử quy trình CD: fetch_release_models, smoke_test_container và workflow cd.yml."""
import io
import json
import sys
import tarfile
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_release_models as FRM  # noqa: E402
import smoke_test_container as STC  # noqa: E402


def _make_dummy_models(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for name in FRM.REQUIRED_FILES:
        content = json.dumps({"model_version": "test-v1"}) if name.endswith(".json") else b"JOBLIBDATA"
        if isinstance(content, bytes):
            (d / name).write_bytes(content)
        else:
            (d / name).write_text(content, encoding="utf-8")
    return d


def test_pack_verify_and_safe_extract_roundtrip(tmp_path):
    src = _make_dummy_models(tmp_path / "src_models")
    assert FRM.verify_models_dir(src) == []
    archive = FRM.pack_models(src, tmp_path / "out" / "models.tar.gz")
    assert archive.is_file()

    dest = tmp_path / "extracted"
    FRM.safe_extract_tar(archive, dest)
    assert FRM.verify_models_dir(dest) == []


def test_safe_extract_rejects_traversal_and_symlink(tmp_path):
    trav_tar = tmp_path / "trav.tar.gz"
    with tarfile.open(trav_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../evil.txt")
        data = b"bad"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="traversal"):
        FRM.safe_extract_tar(trav_tar, tmp_path / "d1")

    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo("model_info.json")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="tệp thường"):
        FRM.safe_extract_tar(sym_tar, tmp_path / "d2")


def test_fetch_from_release_404_is_graceful(tmp_path):
    out_dir = tmp_path / "models"
    out_dir.mkdir()
    marker = out_dir / "keep.txt"
    marker.write_text("ok", encoding="utf-8")

    def fake_urlopen(req, timeout=30):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    rc = FRM.main(["--repo", "owner/repo", "--tag", "models-latest", "--out", str(out_dir)], urlopen_fn=fake_urlopen)
    assert rc == 0
    assert FRM.verify_models_dir(out_dir) == list(FRM.REQUIRED_FILES)
    assert marker.read_text(encoding="utf-8") == "ok"


def _mock_request(health_failures=0, root_html='<html><div id="root"></div><script src="/assets/index.js"></script></html>',
                  bad_predict_code=422, img_code=200):
    state = {"health_calls": 0}

    def req(method, url, payload=None, timeout=15):
        if url.endswith("/health"):
            state["health_calls"] += 1
            if state["health_calls"] <= health_failures:
                return 503, {"content-type": "application/json"}, b'{"status":"model_unavailable"}'
            body = json.dumps({"status": "ok", "model_version": "v1", "models": ["linear_regression", "random_forest", "xgboost"]}).encode()
            return 200, {"content-type": "application/json"}, body
        if url.endswith("/"):
            return 200, {"content-type": "text/html; charset=utf-8"}, root_html.encode()
        if url.endswith("/api/meta"):
            return 200, {"content-type": "application/json"}, json.dumps({
                "catalog_max_year": 2025, "default_model": "xgboost",
                "models": {"xgboost": "XGBoost"}, "valuation_brand_models": {"toyota": ["vios"]},
            }).encode()
        if url.endswith("/api/predict"):
            if payload["values"].get("year") == 1800:
                return bad_predict_code, {"content-type": "application/json"}, b'{"detail":"bad"}'
            return 200, {"content-type": "application/json"}, json.dumps({
                "prediction_id": "abc123", "price": 450000000.0, "all": [{}, {}, {}],
            }).encode()
        if url.endswith("/api/recommend"):
            return 200, {"content-type": "application/json"}, json.dumps({
                "items": [{"brand": "toyota", "model": "vios", "image_url": "/car-images/toyota/vios.jpg?v=1"}],
            }).encode()
        if "/car-images/" in url:
            if img_code != 200:
                return img_code, {"content-type": "application/json"}, b"{}"
            return 200, {"content-type": "image/jpeg"}, b"\xff\xd8\xff" + b"0" * 1500
        if url.endswith("/api/monitoring"):
            return 200, {"content-type": "application/json"}, json.dumps({"n_predictions": 1, "n_errors": 1}).encode()
        raise AssertionError(f"URL không mong đợi: {url}")

    return req


def test_smoke_test_retries_503_and_passes():
    res = STC.run_smoke_tests("http://127.0.0.1:18000", timeout=20, request_fn=_mock_request(health_failures=2), sleep_fn=lambda _: None)
    assert res["health"]["model_version"] == "v1"
    assert res["image_url"].startswith("/car-images/")


def test_smoke_test_failure_cases():
    with pytest.raises(AssertionError, match="React SPA"):
        STC.run_smoke_tests("http://127.0.0.1:18000", request_fn=_mock_request(root_html="<html>legacy</html>"), sleep_fn=lambda _: None)
    with pytest.raises(AssertionError, match="422"):
        STC.run_smoke_tests("http://127.0.0.1:18000", request_fn=_mock_request(bad_predict_code=200), sleep_fn=lambda _: None)
    with pytest.raises(AssertionError, match="GET /car-images/"):
        STC.run_smoke_tests("http://127.0.0.1:18000", request_fn=_mock_request(img_code=404), sleep_fn=lambda _: None)


def test_cd_workflow_yaml_structure():
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8"))
    # Lưu ý PyYAML parse key `on:` ở PyYAML 1.1 là True nếu không đọc string; kiểm tra cả hai
    triggers = wf.get("on") if "on" in wf else wf.get(True)
    assert triggers["workflow_run"]["workflows"] == ["CI"]
    assert "workflow_dispatch" in triggers
    steps = wf["jobs"]["deploy"]["steps"]
    names = [s.get("name", "") for s in steps]
    smoke_idx = next(i for i, n in enumerate(names) if "Smoke test" in n)
    push_idx = next(i for i, s in enumerate(steps) if (s.get("with") or {}).get("push") is True)
    assert smoke_idx < push_idx
    raw_txt = (ROOT / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")
    assert "car-price-api" in raw_txt
    assert "/-n-chuy-n-ng-nh" not in raw_txt
