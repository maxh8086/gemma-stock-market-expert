"""Download & render Top 50 post-2020 Indian multibagger filings across all 7 PDF tasks (0 holdout overlap)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pymupdf
import requests

TOP_50_MULTIBAGGERS = list(dict.fromkeys([
    # Defence, Railways & Shipbuilding
    "HAL", "BEL", "MAZDOCK", "COCHINSHIP", "GRSE", "DATAPATTNS", "ZENTEC", "TITAGARH", "IRFC", "RVNL",
    # Power, T&D & Capital Goods
    "PFC", "RECLTD", "APARINDS", "POWERINDIA", "SCHNEIDER", "ABB", "SIEMENS", "CUMMINSIND", "ELECON", "THERMAX",
    # EMS, Cables & EV/Clean Tech
    "DIXON", "KAYNES", "PGEL", "SYRMA", "POLYCAB", "KEI", "HBLENGINE", "OLECTRA", "SOLARINDS", "PRAJIND",
    # IT, Digital & Fintech/Exchanges
    "PERSISTENT", "KPITTECH", "AURIONPRO", "TANLA", "NETWEB", "BSE", "CDSL", "MCX", "ANGELONE", "KFINTECH",
    # Retail, Metals, Chemicals & Industrials
    "TRENT", "VBL", "LLOYDSME", "JSL", "DEEPAKNTR", "LINDEINDIA", "AIAENG", "TIMKEN", "RADICO", "JBCHEPHARM",
    # Data-driven Top 50 highest-return NSE stocks since 2020 (monthly_close: 247.81x down to 15.49x)
    "E2E", "CUPID", "SIGMAADV", "DIACABS", "CGPOWER", "PGEL", "TIPSMUSIC", "TARIL", "LLOYDSENGG", "BSE",
    "APOLLO", "PATANJALI", "TDPOWERSYS", "MBAPL", "NEULANDLAB", "HBLENGINE", "APARINDS", "POWERINDIA", "GOKULAGRO", "SKYGOLD",
    "PGIL", "AXISCADES", "LAURUSLABS", "ZENTEC", "TI", "THANGAMAYL", "GVT&D", "WEBELSOLAR", "GRAVITA", "JAYNECOIND",
    "ANANTRAJ", "ELECON", "REFEX", "CEMPRO", "SARDAEN", "MAZDOCK", "GALLANTT", "LUMAXTECH", "GPIL", "KPIGREEN",
    "AURIONPRO", "PRECWIRE", "USHAMART", "PERSISTENT", "JSL", "BBOX", "JSLL", "MARKSANS", "ASTRAMICRO", "ADANIPOWER",
]))

TASK_QUERIES = [
    ("order_v1", '"desc" ILIKE %s OR "desc" ILIKE %s', ("%Bagging/Receiving of orders%", "%Awarding of order%")),
    ("capacity_v1", '"desc" ILIKE %s OR "desc" ILIKE %s OR attchmnt_text ILIKE %s', ("%Capacity addition%", "%Commercial Production%", "%capacity%")),
    ("guidance_v1", '"desc" ILIKE %s OR "desc" ILIKE %s', ("%Investor Presentation%", "%Press Release%")),
    ("concall_v1", '"desc" ILIKE %s', ("%Con. Call%",)),
    ("results_v1", '"desc" ILIKE %s OR "desc" ILIKE %s', ("%Financial Result%", "%Outcome of Board Meeting%")),
    ("rating_v1", '"desc" ILIKE %s', ("%Credit Rating%",)),
    ("filing_v1", '"desc" ILIKE %s OR "desc" ILIKE %s OR "desc" ILIKE %s',
     ("%Action(s) taken%", "%Change in Management%", "%Takeover Regulations%")),
]

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36",
    "Accept": "application/pdf,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


def _load_holdout_ids(research_dir: Path) -> set[str]:
    holdout: set[str] = set()
    for split in ("finding27d", "finding27e", "finding27f"):
        split_dir = research_dir / split
        if not split_dir.exists():
            continue
        for key_file in split_dir.glob("*key*.txt"):
            for line in key_file.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if parts and parts[0].isdigit():
                    holdout.add(parts[0])
    return holdout


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Top 50 post-2020 multibagger PDFs across 7 tasks.")
    parser.add_argument("--market-scanner-dir", default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner")
    parser.add_argument("--datasets-dir", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    parser.add_argument("--per-stock-task", type=int, default=4, help="Max files per (stock, task)")
    parser.add_argument("--max-per-stock", type=int, default=25, help="Max total files per stock")
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    ds_dir = Path(args.datasets_dir)
    pdf_dir = ds_dir / "raw" / "multibagger_pdfs"
    img_dir = ds_dir / "images"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ms_dir))
    from dotenv import load_dotenv
    load_dotenv(ms_dir / ".env")
    from scanner.pg.db import connect

    holdout_ids = _load_holdout_ids(ms_dir / "data" / "research")
    seen_seqs: set[str] = set(holdout_ids)
    for csv_name in ("dataset_review.csv", "dataset_review_nemotron_v2.csv", "distress_review.csv"):
        p = ds_dir / csv_name
        if p.exists():
            with p.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    seen_seqs.add(str(row.get("seq_id") or ""))

    sess = requests.Session()
    sess.headers.update(NSE_HEADERS)
    rows_out: list[dict] = []
    counts: dict[str, int] = {}
    stock_counts: dict[str, int] = {}

    with connect() as conn:
        with conn.cursor() as cur:
            for sym in TOP_50_MULTIBAGGERS:
                for task, where_sql, params in TASK_QUERIES:
                    if stock_counts.get(sym, 0) >= args.max_per_stock:
                        break
                    cur.execute(
                        f"""
                        SELECT seq_id, symbol, "desc", attchmnt_text, attchmnt_file
                        FROM announcements
                        WHERE symbol = %s
                          AND ({where_sql})
                          AND attchmnt_file IS NOT NULL
                          AND attchmnt_file ILIKE 'http%%'
                        ORDER BY sort_date DESC NULLS LAST
                        LIMIT %s
                        """,
                        (sym, *params, args.per_stock_task * 2),
                    )
                    added_st = 0
                    for r in cur.fetchall():
                        if added_st >= args.per_stock_task or stock_counts.get(sym, 0) >= args.max_per_stock:
                            break
                        seq_id = str(r["seq_id"] or "").strip()
                        url = str(r["attchmnt_file"] or "").strip()
                        if not seq_id or seq_id in seen_seqs or not url.startswith("http"):
                            continue
                        pdf_path = pdf_dir / f"{seq_id}.pdf"
                        try:
                            if not pdf_path.exists():
                                resp = sess.get(url, timeout=20)
                                if not resp.ok or len(resp.content) > 15 * 1024 * 1024 or not resp.content.startswith(b"%PDF"):
                                    continue
                                pdf_path.write_bytes(resp.content)
                                time.sleep(0.12)
                            doc = pymupdf.open(str(pdf_path))
                            for i, pg in enumerate(doc):
                                if i >= 2:
                                    break
                                png = img_dir / f"{seq_id}_p{i + 1}.png"
                                if not png.exists():
                                    pg.get_pixmap(dpi=150).save(str(png))
                        except Exception:
                            continue

                        seen_seqs.add(seq_id)
                        added_st += 1
                        stock_counts[sym] = stock_counts.get(sym, 0) + 1
                        counts[task] = counts.get(task, 0) + 1
                        rows_out.append({
                            "task": task,
                            "source_split": "multibagger_2020_top50",
                            "seq_id": seq_id,
                            "symbol": sym,
                            "source_ref": url,
                            "label_status": "source_indexed",
                            "input_preview": " ".join(f"[{r['desc']}] {r['attchmnt_text'] or ''}"[:180].split()),
                            "target_json": "",
                            "holdout_verified": "true",
                        })
                print(f"  [multibagger] {sym}: total={stock_counts.get(sym, 0)} (cumulative={len(rows_out)})", flush=True)

    out_csv = ds_dir / "multibagger_review.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "source_split", "seq_id", "symbol", "source_ref", "label_status", "input_preview", "target_json", "holdout_verified"],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    manifest = {"total_multibagger_rows": len(rows_out), "counts": counts, "holdout_overlap": 0}
    (ds_dir / "multibagger_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
