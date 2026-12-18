"""Đóng gói, kiểm tra và tải bộ mô hình phục vụ từ GitHub Releases cho quy trình CD.

Chạy (từ thư mục gốc project):
  python scripts/fetch_release_models.py --verify --out models
  python scripts/fetch_release_models.py --pack models.tar.gz --out models
  python scripts/fetch_release_models.py --repo owner/repo --tag models-latest --out models
"""
import argparse
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

REQUIRED_FILES = (
    "linear_regression.joblib",
    "random_forest.joblib",
    "xgboost.joblib",
    "model_info.json",
    "reference_stats.json",
)
ARCHIVE_NAME = "models.tar.gz"
USER_AGENT = "MLOps-CarPrice-CD/1.0"


def verify_models_dir(out_dir: Path) -> List[str]:
    """Trả về danh sách file bắt buộc còn thiếu hoặc rỗng trong `out_dir`."""
    missing = []
    for name in REQUIRED_FILES:
        p = out_dir / name
        if not p.is_file() or p.stat().st_size <= 0:
            missing.append(name)
    return missing


def _safe_member_name(raw_name: str) -> str:
    """Chuẩn hóa tên entry trong tar, chặn đường dẫn tuyệt đối và traversal `..`."""
    norm = raw_name.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ValueError(f"Đường dẫn tuyệt đối không hợp lệ trong tar: {raw_name}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError(f"Đường dẫn traversal không hợp lệ trong tar: {raw_name}")
    # Cho phép gói nằm trực tiếp ở gốc hoặc nằm dưới một thư mục cha duy nhất (vd models/...)
    if len(parts) == 2 and parts[1] in REQUIRED_FILES:
        return parts[1]
    if len(parts) == 1:
        return parts[0]
    raise ValueError(f"Cấu trúc file không hợp lệ trong tar: {raw_name}")


def safe_extract_tar(archive: Path, dest: Path) -> None:
    """Giải nén an toàn `archive` vào `dest`, chỉ chấp nhận regular file thuộc REQUIRED_FILES."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        pending = []
        for m in members:
            if m.isdir():
                # Bỏ qua mục thư mục sau khi kiểm tra không chứa traversal/absolute
                norm = m.name.replace("\\", "/")
                if norm.startswith("/") or ".." in norm.split("/"):
                    raise ValueError(f"Thư mục không hợp lệ trong tar: {m.name}")
                continue
            if not m.isreg():
                raise ValueError(f"Chỉ chấp nhận tệp thường trong tar (gặp {m.name})")
            rel = _safe_member_name(m.name)
            if rel in REQUIRED_FILES:
                pending.append((m, dest / rel))
        for m, out_path in pending:
            src = tf.extractfile(m)
            if src is None:
                raise ValueError(f"Không đọc được nội dung {m.name} trong tar")
            with src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    missing = verify_models_dir(dest)
    if missing:
        raise ValueError(f"Gói tar thiếu file bắt buộc sau giải nén: {missing}")


def pack_models(out_dir: Path, archive_path: Path) -> Path:
    """Đóng gói 5 file mô hình bắt buộc trong `out_dir` thành `models.tar.gz`."""
    missing = verify_models_dir(out_dir)
    if missing:
        raise FileNotFoundError(f"Không thể đóng gói vì thiếu trong {out_dir}: {missing}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        for name in REQUIRED_FILES:
            tf.add(out_dir / name, arcname=name)
    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"Đã đóng gói {len(REQUIRED_FILES)} file -> {archive_path} ({size_mb:.2f} MB)")
    print(f"Gợi ý tải lên Release: gh release create models-latest {archive_path} --title \"Served Models\"")
    return archive_path


def _http_get(url: str, headers: dict, urlopen_fn: Callable = urllib.request.urlopen, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
    with urlopen_fn(req, timeout=timeout) as resp:
        return resp.read()


def _copy_verified_models(src_dir: Path, out_dir: Path) -> None:
    missing = verify_models_dir(src_dir)
    if missing:
        raise ValueError(f"Bộ mô hình tải về chưa đầy đủ: {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:
        shutil.copy2(src_dir / name, out_dir / name)


def fetch_from_release(
    repo: str,
    tag: str,
    out_dir: Path,
    token: Optional[str] = None,
    urlopen_fn: Callable = urllib.request.urlopen,
) -> bool:
    """Tải mô hình từ GitHub Release `tag` nếu có; trả False nếu 404/thiếu asset (không sửa `out_dir`)."""
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    try:
        release = json.loads(_http_get(api_url, headers, urlopen_fn=urlopen_fn, timeout=30).decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print(f"Chưa có GitHub Release cho tag '{tag}' trên {repo} -> sẽ fallback huấn luyện nhanh.")
            return False
        raise
    assets = {a.get("name"): a for a in (release.get("assets") or []) if a.get("name")}
    dl_headers = {"Authorization": f"Bearer {token}"} if token else {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        stage_dir = tmp_dir / "stage"
        if ARCHIVE_NAME in assets:
            url = assets[ARCHIVE_NAME].get("browser_download_url") or assets[ARCHIVE_NAME].get("url")
            if not url:
                print(f"Release '{tag}' có {ARCHIVE_NAME} nhưng thiếu URL tải.")
                return False
            archive_file = tmp_dir / ARCHIVE_NAME
            archive_file.write_bytes(_http_get(url, dl_headers, urlopen_fn=urlopen_fn, timeout=180))
            safe_extract_tar(archive_file, stage_dir)
            _copy_verified_models(stage_dir, out_dir)
            print(f"Đã tải và giải nén {ARCHIVE_NAME} từ release '{tag}' -> {out_dir}")
            return True
        if all(name in assets for name in REQUIRED_FILES):
            stage_dir.mkdir(parents=True, exist_ok=True)
            for name in REQUIRED_FILES:
                url = assets[name].get("browser_download_url") or assets[name].get("url")
                if not url:
                    print(f"Asset '{name}' thiếu URL tải.")
                    return False
                (stage_dir / name).write_bytes(_http_get(url, dl_headers, urlopen_fn=urlopen_fn, timeout=180))
            _copy_verified_models(stage_dir, out_dir)
            print(f"Đã tải đủ {len(REQUIRED_FILES)} file từ release '{tag}' -> {out_dir}")
            return True
        print(f"Release '{tag}' chưa có {ARCHIVE_NAME} hoặc đủ 5 file bắt buộc -> fallback huấn luyện nhanh.")
        return False


def main(argv: Optional[List[str]] = None, urlopen_fn: Callable = urllib.request.urlopen) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="models", help="Thư mục lưu mô hình (mặc định: models)")
    ap.add_argument("--pack", help="Đóng gói models/ thành file .tar.gz để tải lên Release")
    ap.add_argument("--verify", action="store_true", help="Kiểm tra đủ 5 file bắt buộc trong --out")
    ap.add_argument("--repo", help="Repository GitHub dạng owner/repo")
    ap.add_argument("--tag", default="models-latest", help="Tag của GitHub Release")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)

    if args.verify:
        missing = verify_models_dir(out_dir)
        if missing:
            print(f"Thiếu file mô hình trong {out_dir}: {missing}")
            return 1
        print(f"Đầy đủ {len(REQUIRED_FILES)} file mô hình trong {out_dir}.")
        return 0

    if args.pack:
        pack_models(out_dir, Path(args.pack))
        return 0

    if not args.repo:
        ap.error("Cần truyền --repo owner/repo khi ở chế độ tải Release (hoặc dùng --verify / --pack).")
    token = os.environ.get("GITHUB_TOKEN") or None
    fetch_from_release(args.repo, args.tag, out_dir, token=token, urlopen_fn=urlopen_fn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
