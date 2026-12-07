"""Render PDF pages (max 2 pages/filing at 150 DPI) for multimodal vision+text training."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import pymupdf
import requests

PDF_TASKS = {"order_v1", "capacity_v1", "guidance_v1", "concall_v1", "results_v1", "rating_v1", "filing_v1"}
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36",
    "Accept": "application/pdf,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


def render_pdf(pdf_path: Path, out_dir: Path, seq_id: str, max_pages: int = 2, dpi: int = 150) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_paths: list[str] = []
    doc = pymupdf.open(str(pdf_path))
    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        out_file = out_dir / f"{seq_id}_p{i + 1}.png"
        if not out_file.exists():
            page.get_pixmap(dpi=dpi).save(str(out_file))
        rel_paths.append(f"images/{seq_id}_p{i + 1}.png")
    return rel_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDF page PNGs for local and PG-indexed training filings.")
    parser.add_argument("--market-scanner-dir", default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner")
    parser.add_argument("--datasets-dir", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    parser.add_argument("--download-pg-pdfs", action="store_true", help="Download & render NSE PDFs for all 7 PDF-backed task types")
    parser.add_argument("--attach-jsonl", action="store_true", help="Attach image_paths to train_multitask.jsonl (run when labeler is idle)")
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    ds_dir = Path(args.datasets_dir)
    img_dir = ds_dir / "images"
    raw_pg_dir = ds_dir / "raw" / "pg_pdfs"
    img_dir.mkdir(parents=True, exist_ok=True)

    rendered_map: dict[str, list[str]] = {}
    for split in ("finding27", "finding27b", "finding27c"):
        pdf_dir = ms_dir / "data" / "research" / split / "pdf"
        if not pdf_dir.exists():
            continue
        for pdf_path in sorted(pdf_dir.glob("*.pdf")):
            seq_id = pdf_path.stem
            try:
                rendered_map[seq_id] = render_pdf(pdf_path, img_dir, seq_id)
            except Exception:
                continue

    print(f"Local finding27/b/c PDFs rendered: {len(rendered_map)}", flush=True)

    if args.download_pg_pdfs:
        raw_pg_dir.mkdir(parents=True, exist_ok=True)
        csv_path = ds_dir / "dataset_review.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            review_rows = list(csv.DictReader(f))

        ok_pg = 0
        fail_pg = 0
        sess = requests.Session()
        sess.headers.update(NSE_HEADERS)

        for r in review_rows:
            if r.get("task") not in PDF_TASKS:
                continue
            seq_id = r["seq_id"]
            src = r.get("source_ref") or ""
            p1 = img_dir / f"{seq_id}_p1.png"
            if p1.exists():
                rendered_map[seq_id] = [f"images/{p.name}" for p in sorted(img_dir.glob(f"{seq_id}_p*.png"))]
                ok_pg += 1
                continue
            if not src.startswith("http"):
                continue
            pdf_file = raw_pg_dir / f"{seq_id}.pdf"
            try:
                if not pdf_file.exists():
                    resp = sess.get(src, timeout=20)
                    if not resp.ok or len(resp.content) > 15 * 1024 * 1024 or not resp.content.startswith(b"%PDF"):
                        fail_pg += 1
                        continue
                    pdf_file.write_bytes(resp.content)
                    time.sleep(0.15)
                rendered_map[seq_id] = render_pdf(pdf_file, img_dir, seq_id)
                ok_pg += 1
            except Exception:
                fail_pg += 1
            if (ok_pg + fail_pg) % 25 == 0:
                print(f"  [pg_pdfs] ok={ok_pg} fail={fail_pg}", flush=True)

        print(f"PG PDFs finished: ok={ok_pg} fail={fail_pg} total_rendered={len(rendered_map)}", flush=True)

    if args.attach_jsonl:
        jsonl_path = ds_dir / "train_multitask.jsonl"
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        attached = 0
        for r in rows:
            imgs = rendered_map.get(r["seq_id"]) or [f"images/{p.name}" for p in sorted(img_dir.glob(f"{r['seq_id']}_p*.png"))]
            if imgs:
                r["image_paths"] = imgs
                attached += 1
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Attached image_paths to {attached}/{len(rows)} rows in {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
