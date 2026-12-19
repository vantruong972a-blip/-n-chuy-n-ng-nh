"""Chạy pipeline thu thập dữ liệu mới hợp lệ (API/CSV mở + feedback/contribution) vào Data/ingested/.

Ví dụ:
  python scripts/ingest_data.py --dry-run
  python scripts/ingest_data.py --feed-url https://example.com/cars.csv --feed-kind csv_url --feed-name open_cars
  python scripts/ingest_data.py --run-preprocess
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
import ingestion  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources-file", default=str(C.INGESTED_DIR / ingestion.SOURCES_FILE))
    ap.add_argument("--logs-dir", default=str(C.LOGS))
    ap.add_argument("--out-dir", default=str(C.INGESTED_DIR))
    ap.add_argument("--feed-url", default=os.environ.get("INGEST_FEED_URL", ""))
    ap.add_argument("--feed-kind", choices=["csv_url", "json_api"], default="csv_url")
    ap.add_argument("--feed-name", default="external_feed")
    ap.add_argument("--feed-json-path", default="")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra và xem số dòng mới, không ghi file")
    ap.add_argument("--run-preprocess", action="store_true", help="Tự động chạy src/preprocess.py nếu có dữ liệu mới")
    ap.add_argument("--json-out", default="", help="Ghi báo cáo JSON ra file tùy chọn")
    args = ap.parse_args(argv)

    extra_feeds = []
    feed_url = (args.feed_url or "").strip()
    if feed_url:
        cfg = {
            "name": args.feed_name,
            "kind": args.feed_kind,
            "url": feed_url,
            "json_path": args.feed_json_path,
            "license": "configured_via_cli_or_env",
        }
        if os.environ.get("INGEST_FEED_TOKEN", "").strip():
            cfg["auth_env"] = "INGEST_FEED_TOKEN"
        extra_feeds.append(cfg)

    report = ingestion.run_ingestion(
        sources_file=Path(args.sources_file),
        logs_dir=Path(args.logs_dir),
        ingested_dir=Path(args.out_dir),
        extra_feeds=extra_feeds,
        dry_run=args.dry_run,
    )
    print(f"Thu thập hoàn tất (dry_run={report['dry_run']}): tổng {report['new_rows_total']} dòng mới.")
    for r in report["results"]:
        print(f"  - {r['source']}: {r['status']} (+{r['new_rows']} dòng{', file=' + r['file'] if r.get('file') else ''})")
    for e in report["errors"]:
        print(f"  ! {e['source']}: {e['error']}", file=sys.stderr)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.run_preprocess and report["new_rows_total"] > 0 and not args.dry_run and not report["errors"]:
        import preprocess
        preprocess.main()

    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
