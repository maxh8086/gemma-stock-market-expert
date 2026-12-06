"""Holdout-safe multi-task dataset builder for gemma-stock-market-expert (250-300 rows/task)."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

TARGET_PER_TASK = 275  # Within 250-300 samples per task type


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
        for json_file in split_dir.glob("*.json"):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8", errors="replace"))
                if isinstance(data, dict):
                    for k in data.keys():
                        if str(k).isdigit():
                            holdout.add(str(k))
            except Exception:
                pass
    return holdout


def _load_text(split_dir: Path, seq_id: str) -> str:
    md_path = split_dir / "text" / "pypdf" / f"{seq_id}.md"
    if md_path.exists():
        return md_path.read_text(encoding="utf-8", errors="replace")
    pdf_path = split_dir / "pdf" / f"{seq_id}.pdf"
    if pdf_path.exists():
        import pypdf

        reader = pypdf.PdfReader(str(pdf_path))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    return ""


def _inr_to_amount_unit(val_inr: float | int | None) -> tuple[float | None, str | None, str]:
    if val_inr is None:
        return None, None, "absent"
    v = float(val_inr)
    if v >= 1e7:
        return round(v / 1e7, 4), "crore", "stated"
    if v >= 1e5:
        return round(v / 1e5, 4), "lakh", "stated"
    return round(v, 2), "rupees", "stated"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 250-300/task holdout-safe multi-task dataset & review CSV.")
    parser.add_argument("--market-scanner-dir", default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    parser.add_argument("--per-task", type=int, default=TARGET_PER_TASK)
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    sys.path.insert(0, str(ms_dir))
    from dotenv import load_dotenv
    load_dotenv(ms_dir / ".env")
    from scanner.llm import PROMPTS, TEXT_SLOT, decode_glyphs
    from scanner.pg.db import connect

    research_dir = ms_dir / "data" / "research"
    holdout_ids = _load_holdout_ids(research_dir)

    seen_seqs: set[str] = set(holdout_ids)
    train_rows: list[dict] = []
    review_rows: list[dict] = []

    def add_review(task: str, split: str, seq_id: str, symbol: str, source_ref: str,
                   preview: str, target_obj: dict | None, status: str) -> None:
        review_rows.append({
            "task": task,
            "source_split": split,
            "seq_id": seq_id,
            "symbol": symbol,
            "source_ref": source_ref,
            "label_status": status,
            "input_preview": " ".join((preview or "")[:180].split()),
            "target_json": json.dumps(target_obj, ensure_ascii=False) if target_obj is not None else "",
            "holdout_verified": "true",
        })

    # 1. order_v1: 148 ground-truth rows from finding27/27b/27c + remaining from Postgres announcements
    order_count = 0
    for split in ("finding27", "finding27b", "finding27c"):
        split_dir = research_dir / split
        if not split_dir.exists():
            continue
        for tf in sorted(list(split_dir.glob("truth*.txt")) + list(split_dir.glob("key*.json"))):
            try:
                items = json.loads(tf.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(items, list):
                continue
            for item in items:
                if order_count >= args.per_task:
                    break
                seq_id = str(item.get("seq_id") or "").strip()
                if not seq_id or seq_id in seen_seqs:
                    continue
                text = decode_glyphs(_load_text(split_dir, seq_id))
                if not text.strip():
                    continue
                seen_seqs.add(seq_id)
                event = item.get("event") or "other"
                val_inr = item.get("new_order_value_inr")
                months = item.get("execution_months")
                amt, unit, basis = _inr_to_amount_unit(val_inr)
                target = {
                    "reason": f"Ground-truth {event} classification from {split}.",
                    "event": event,
                    "order_amount": amt,
                    "order_unit": unit,
                    "currency": "INR" if amt is not None else None,
                    "inr_amount": amt,
                    "inr_unit": unit,
                    "value_basis": basis,
                    "counterparty": None,
                    "counterparty_type": None,
                    "execution_months": months,
                    "order_count": 1 if event == "new_order" else None,
                    "notes": item.get("note") or None,
                }
                prompt = PROMPTS["order_v1"].replace(TEXT_SLOT, text[:8000])
                train_rows.append({
                    "task": "order_v1",
                    "source_split": split,
                    "seq_id": seq_id,
                    "symbol": item.get("symbol") or "",
                    "source_ref": f"data/research/{split}/pdf/{seq_id}.pdf",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                    ],
                })
                add_review("order_v1", split, seq_id, item.get("symbol") or "",
                           f"data/research/{split}/pdf/{seq_id}.pdf", text, target, "ground_truth")
                order_count += 1

    # Helper to pull remaining non-holdout rows from Postgres announcements
    pg_task_queries = [
        ("order_v1", args.per_task - order_count,
         '"desc" ILIKE %s OR "desc" ILIKE %s',
         ("%Bagging/Receiving of orders%", "%Awarding of order%")),
        ("capacity_v1", args.per_task,
         '"desc" ILIKE %s OR "desc" ILIKE %s OR attchmnt_text ILIKE %s',
         ("%Capacity addition%", "%Commercial Production%", "%capacity expansion%")),
        ("guidance_v1", args.per_task,
         '"desc" ILIKE %s',
         ("%Investor Presentation%",)),
        ("concall_v1", args.per_task,
         '"desc" ILIKE %s',
         ("%Con. Call%",)),
        ("results_v1", args.per_task,
         '"desc" ILIKE %s OR "desc" ILIKE %s',
         ("%Financial Result%", "%Outcome of Board Meeting%")),
        ("rating_v1", args.per_task,
         '"desc" ILIKE %s',
         ("%Credit Rating%",)),
        ("filing_v1", args.per_task,
         '"desc" ILIKE %s OR "desc" ILIKE %s OR "desc" ILIKE %s',
         ("%Change in Management%", "%Action(s) taken%", "%Takeover Regulations%")),
    ]

    with connect() as conn:
        with conn.cursor() as cur:
            for task_name, needed, where_sql, params in pg_task_queries:
                if needed <= 0:
                    continue
                cur.execute(
                    f"""
                    SELECT seq_id, symbol, "desc", attchmnt_text, attchmnt_file, an_dt
                    FROM announcements
                    WHERE ({where_sql})
                      AND attchmnt_text IS NOT NULL
                      AND length(attchmnt_text) > 20
                    ORDER BY sort_date DESC NULLS LAST
                    LIMIT %s
                    """,
                    (*params, needed * 3),
                )
                added = 0
                for row in cur.fetchall():
                    if added >= needed:
                        break
                    seq_id = str(row["seq_id"] or "").strip()
                    if not seq_id or seq_id in seen_seqs:
                        continue
                    seen_seqs.add(seq_id)
                    src = row["attchmnt_file"] or f"pg:announcements:{seq_id}"
                    add_review(
                        task_name,
                        "pg_announcements",
                        seq_id,
                        row["symbol"] or "",
                        src,
                        f"[{row['desc']}] {row['attchmnt_text']}",
                        None,
                        "source_indexed",
                    )
                    added += 1

            # corporate: 275 deterministic rows from corporate_actions
            cur.execute(
                """
                SELECT isin, symbol, subject, ex_date
                FROM corporate_actions
                WHERE subject ILIKE %s OR subject ILIKE %s OR subject ILIKE %s
                ORDER BY ex_date DESC NULLS LAST
                LIMIT %s
                """,
                ("%Bonus%", "%Demerger%", "%Split%", args.per_task * 2),
            )
            corp_added = 0
            for idx, row in enumerate(cur.fetchall()):
                if corp_added >= args.per_task:
                    break
                seq_id = f"ca_{row['isin']}_{row['ex_date']}_{idx}"
                subj = row["subject"] or ""
                kind = "bonus" if "bonus" in subj.lower() else ("demerger" if "demerger" in subj.lower() else "split")
                target = {"action_type": kind, "subject": subj, "ex_date": str(row["ex_date"] or "")}
                src = f"pg:corporate_actions:{row['isin']}:{row['ex_date']}"
                train_rows.append({
                    "task": "corporate",
                    "source_split": "pg_corporate_actions",
                    "seq_id": seq_id,
                    "symbol": row["symbol"] or "",
                    "source_ref": src,
                    "messages": [
                        {"role": "user", "content": f"Extract structured corporate action JSON from: {subj} (Ex-Date: {row['ex_date']})"},
                        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                    ],
                })
                add_review("corporate", "pg_corporate_actions", seq_id, row["symbol"] or "", src, subj, target, "ground_truth")
                corp_added += 1

            # conclude & smart_decision: 275 symbols each from sqlite fundamental table
    scon = sqlite3.connect(str(research_dir / "market_research.sqlite"))
    fund_syms = [
        r[0] for r in scon.execute(
            "SELECT symbol FROM fundamental GROUP BY symbol HAVING COUNT(*) >= 5 ORDER BY symbol LIMIT ?",
            (args.per_task * 2,),
        ).fetchall()
    ]
    for task_name in ("conclude", "smart_decision"):
        added = 0
        for sym in fund_syms:
            if added >= args.per_task:
                break
            seq_id = f"{task_name}_{sym}"
            src = f"sqlite:fundamental:{sym}"
            metrics = scon.execute(
                "SELECT metric, value FROM fundamental WHERE symbol=? LIMIT 4", (sym,)
            ).fetchall()
            preview = f"symbol={sym} " + " ".join(f"{m}={v}" for m, v in metrics)
            add_review(task_name, "sqlite_fundamental", seq_id, sym, src, preview, None, "source_indexed")
            added += 1
    scon.close()

    overlap = [r["seq_id"] for r in review_rows if r["seq_id"] in holdout_ids]
    assert not overlap, f"Holdout leak detected: {overlap}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / "train_multitask.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = out_dir / "dataset_review.csv"
    fieldnames = [
        "task", "source_split", "seq_id", "symbol", "source_ref",
        "label_status", "input_preview", "target_json", "holdout_verified",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    task_counts: dict[str, int] = {}
    for r in review_rows:
        task_counts[r["task"]] = task_counts.get(r["task"], 0) + 1

    manifest = {
        "total_indexed_rows": len(review_rows),
        "labeled_train_rows": len(train_rows),
        "holdout_seq_ids": len(holdout_ids),
        "holdout_overlap": len(overlap),
        "tasks_indexed": task_counts,
        "target_per_task": args.per_task,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
