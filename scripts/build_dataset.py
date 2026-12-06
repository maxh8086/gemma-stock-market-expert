"""Holdout-safe multi-task dataset builder for gemma-stock-market-expert."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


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
    parser = argparse.ArgumentParser(description="Build holdout-checked multi-task training JSONL.")
    parser.add_argument(
        "--market-scanner-dir",
        default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner",
        help="Path to Market-Scanner checkout",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "datasets"),
        help="Output dataset directory",
    )
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    sys.path.insert(0, str(ms_dir))
    from scanner.llm import PROMPTS, TEXT_SLOT, decode_glyphs

    research_dir = ms_dir / "data" / "research"
    holdout_ids = _load_holdout_ids(research_dir)

    seen_seqs: set[str] = set()
    rows: list[dict] = []
    review_rows: list[dict] = []

    for split in ("finding27", "finding27b", "finding27c"):
        split_dir = research_dir / split
        if not split_dir.exists():
            continue
        truth_files = sorted(list(split_dir.glob("truth*.txt")) + list(split_dir.glob("key*.json")))
        for tf in truth_files:
            try:
                items = json.loads(tf.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            if not isinstance(items, list):
                continue
            for item in items:
                seq_id = str(item.get("seq_id") or "").strip()
                if not seq_id or seq_id in holdout_ids or seq_id in seen_seqs:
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
                rows.append({
                    "task": "order_v1",
                    "source_split": split,
                    "seq_id": seq_id,
                    "symbol": item.get("symbol") or "",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                    ],
                })
                preview = " ".join(text[:240].split())
                review_rows.append({
                    "task": "order_v1",
                    "source_split": split,
                    "seq_id": seq_id,
                    "symbol": item.get("symbol") or "",
                    "event": event,
                    "order_value_inr": val_inr if val_inr is not None else "",
                    "execution_months": months if months is not None else "",
                    "input_preview": preview,
                    "target_json": json.dumps(target, ensure_ascii=False),
                    "holdout_verified": "true",
                })

    overlap = [r["seq_id"] for r in rows if r["seq_id"] in holdout_ids]
    assert not overlap, f"Holdout leak detected: {overlap}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "train_multitask.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = out_dir / "dataset_review.csv"
    fieldnames = [
        "task", "source_split", "seq_id", "symbol", "event",
        "order_value_inr", "execution_months", "input_preview",
        "target_json", "holdout_verified",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    manifest = {
        "total_rows": len(rows),
        "holdout_seq_ids": len(holdout_ids),
        "holdout_overlap": len(overlap),
        "tasks": {"order_v1": len(rows)},
        "sources": {s: sum(1 for r in rows if r["source_split"] == s) for s in ("finding27", "finding27b", "finding27c")},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {jsonl_path} (holdout_overlap=0)")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
