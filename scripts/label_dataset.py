"""Resumable multi-task dataset labeler for gemma-stock-market-expert.

1. Deterministically labels `conclude` and `smart_decision` rows from sqlite `fundamental` metrics.
2. Optionally teacher-labels remaining `source_indexed` announcement rows via local Ollama
   (`hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M`, `think=False`) with strict JSON schemas.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

TASK_SCHEMAS: dict[str, dict] = {
    "capacity_v1": {
        "type": "object",
        "properties": {
            "existing_capacity": {"type": ["number", "null"]},
            "proposed_capacity": {"type": ["number", "null"]},
            "capacity_unit": {"type": ["string", "null"]},
            "capex_amount_cr": {"type": ["number", "null"]},
            "commissioning_target": {"type": ["string", "null"]},
            "is_planned": {"type": "boolean"},
            "summary": {"type": "string"},
        },
        "required": ["existing_capacity", "proposed_capacity", "capacity_unit", "capex_amount_cr", "commissioning_target", "is_planned", "summary"],
    },
    "guidance_v1": {
        "type": "object",
        "properties": {
            "has_guidance": {"type": "boolean"},
            "period": {"type": ["string", "null"]},
            "revenue_or_margin_quote": {"type": ["string", "null"]},
            "tone": {"type": "string", "enum": ["positive", "neutral", "cautious"]},
            "summary": {"type": "string"},
        },
        "required": ["has_guidance", "period", "revenue_or_margin_quote", "tone", "summary"],
    },
    "concall_v1": {
        "type": "object",
        "properties": {
            "demand_outlook": {"type": "string"},
            "margin_capex_commentary": {"type": "string"},
            "key_risks": {"type": "array", "items": {"type": "string"}},
            "management_tone": {"type": "string", "enum": ["bullish", "neutral", "cautious"]},
        },
        "required": ["demand_outlook", "margin_capex_commentary", "key_risks", "management_tone"],
    },
    "results_v1": {
        "type": "object",
        "properties": {
            "statement_type": {"type": "string", "enum": ["audited", "unaudited", "limited_review", "unknown"]},
            "scope": {"type": "string", "enum": ["consolidated", "standalone", "both", "unknown"]},
            "period_label": {"type": ["string", "null"]},
            "auditor_qualification": {"type": "boolean"},
            "summary": {"type": "string"},
        },
        "required": ["statement_type", "scope", "period_label", "auditor_qualification", "summary"],
    },
    "rating_v1": {
        "type": "object",
        "properties": {
            "agency": {"type": ["string", "null"]},
            "rating": {"type": ["string", "null"]},
            "outlook": {"type": ["string", "null"]},
            "debt_quantum_cr": {"type": ["number", "null"]},
            "action": {"type": "string", "enum": ["reaffirmed", "upgraded", "downgraded", "assigned", "other"]},
            "summary": {"type": "string"},
        },
        "required": ["agency", "rating", "outlook", "debt_quantum_cr", "action", "summary"],
    },
    "filing_v1": {
        "type": "object",
        "properties": {
            "filing_category": {"type": "string", "enum": ["kmp_change", "litigation_regulatory", "fundraising", "pledge", "takeover", "other"]},
            "material_impact": {"type": "string", "enum": ["positive", "negative", "neutral"]},
            "summary": {"type": "string"},
        },
        "required": ["filing_category", "material_impact", "summary"],
    },
}


def _safe_float(val) -> float | None:
    try:
        return float(str(val).replace(",", "").strip())
    except Exception:
        return None


def _build_fundamental_rows(
    review_rows: list[dict],
    research_dir: Path,
    existing_ids: set[str],
) -> list[dict]:
    scon = sqlite3.connect(str(research_dir / "market_research.sqlite"))
    added: list[dict] = []

    for r in review_rows:
        if r["task"] not in ("conclude", "smart_decision") or r["seq_id"] in existing_ids:
            continue
        sym = r["symbol"]
        raw_metrics = scon.execute(
            "SELECT metric, value FROM fundamental WHERE symbol=? ORDER BY period_end DESC LIMIT 20",
            (sym,),
        ).fetchall()
        packet: dict[str, float] = {}
        for m, v in raw_metrics:
            fv = _safe_float(v)
            if fv is not None and m not in packet:
                packet[m] = round(fv, 2)
        if not packet:
            continue

        keys = list(packet.keys())
        de = packet.get("Debt to equity") or packet.get("debt_to_equity")
        roe = packet.get("ROE") or packet.get("roe")
        pe = packet.get("Stock P/E") or packet.get("P/E") or packet.get("pe")

        if r["task"] == "conclude":
            positives = []
            concerns = []
            if roe is not None and roe >= 15:
                k = "ROE" if "ROE" in packet else "roe"
                positives.append({"point": f"ROE is {roe}%.", "evidence": [k]})
            if de is not None and de > 1.0:
                k = "Debt to equity" if "Debt to equity" in packet else "debt_to_equity"
                concerns.append({"point": f"Debt to equity is {de}.", "evidence": [k]})
            if not positives:
                positives.append({"point": f"Tracked metric {keys[0]} is {packet[keys[0]]}.", "evidence": [keys[0]]})
            if not concerns:
                concerns.append({"point": f"Monitor {keys[-1]} at {packet[keys[-1]]}.", "evidence": [keys[-1]]})
            stance = "CONSTRUCTIVE" if (roe or 0) >= 15 and (de or 0) <= 1.0 else "BALANCED"
            target = {
                "conclusion": f"{sym} shows a {stance.lower()} fundamental profile based on available metrics.",
                "positives": positives[:4],
                "concerns": concerns[:4],
            }
            user_prompt = (
                f"Fact sheet for {sym}:\n{json.dumps(packet)}\n\n"
                f"Scorecard stance (fixed): {stance}.\n"
                "Write a grounded conclusion (<= 3 sentences), positives, and concerns citing fact-sheet keys."
            )
        else:
            flags = []
            if de is not None and de > 1.5:
                flags.append(f"elevated_leverage:D/E={de}")
            if pe is not None and pe > 60:
                flags.append(f"high_valuation:PE={pe}")
            risk_level = "high" if len(flags) >= 2 else ("medium" if flags else "low")
            target = {
                "symbol": sym,
                "risk_level": risk_level,
                "red_flags": flags,
                "metrics_checked": keys[:6],
            }
            user_prompt = (
                f"Audit accounting and valuation anomalies for {sym} from fundamentals:\n"
                f"{json.dumps(packet)}\nReturn JSON with symbol, risk_level, red_flags, and metrics_checked."
            )

        r["label_status"] = "ground_truth"
        r["target_json"] = json.dumps(target, ensure_ascii=False)
        added.append({
            "task": r["task"],
            "source_split": r["source_split"],
            "seq_id": r["seq_id"],
            "symbol": sym,
            "source_ref": r["source_ref"],
            "messages": [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": r["target_json"]},
            ],
        })
        existing_ids.add(r["seq_id"])

    scon.close()
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Label multi-task rows and update train_multitask.jsonl.")
    parser.add_argument("--market-scanner-dir", default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner")
    parser.add_argument("--datasets-dir", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    parser.add_argument("--teacher-limit", type=int, default=0, help="Max source_indexed rows to teacher-label via Ollama (0 = deterministic only)")
    parser.add_argument("--model", default="hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M")
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    ds_dir = Path(args.datasets_dir)
    jsonl_path = ds_dir / "train_multitask.jsonl"
    csv_path = ds_dir / "dataset_review.csv"
    manifest_path = ds_dir / "manifest.json"

    existing_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing_ids = {r["seq_id"] for r in existing_rows}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        review_rows = list(csv.DictReader(f))

    new_rows = _build_fundamental_rows(review_rows, ms_dir / "data" / "research", existing_ids)
    existing_rows.extend(new_rows)
    print(f"Deterministic fundamental labeling added {len(new_rows)} rows (total labeled={len(existing_rows)})")

    if args.teacher_limit > 0:
        import requests
        sys.path.insert(0, str(ms_dir))
        from dotenv import load_dotenv
        load_dotenv(ms_dir / ".env")
        from scanner.llm import PROMPTS, TEXT_SLOT
        from scanner.pg.db import connect

        labeled_now = 0
        with connect() as conn:
            with conn.cursor() as cur:
                for r in review_rows:
                    if labeled_now >= args.teacher_limit:
                        break
                    if r["label_status"] != "source_indexed" or r["seq_id"] in existing_ids:
                        continue
                    task = r["task"]
                    if task not in TASK_SCHEMAS and task != "order_v1":
                        continue
                    cur.execute("SELECT attchmnt_text FROM announcements WHERE seq_id=%s LIMIT 1", (r["seq_id"],))
                    pg_row = cur.fetchone()
                    if not pg_row or not pg_row["attchmnt_text"]:
                        continue
                    text = pg_row["attchmnt_text"][:6000]
                    if task == "order_v1":
                        prompt = PROMPTS["order_v1"].replace(TEXT_SLOT, text)
                        fmt = None
                    else:
                        prompt = f"Extract structured JSON for task={task} from this Indian exchange filing ({r['symbol']}):\n\n{text}"
                        fmt = TASK_SCHEMAS[task]
                    payload = {
                        "model": args.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "think": False,
                        "options": {"num_ctx": 16384, "num_gpu": 99, "temperature": 0.0},
                    }
                    if fmt:
                        payload["format"] = fmt
                    resp = requests.post("http://127.0.0.1:11434/api/chat", json=payload, timeout=120)
                    if not resp.ok:
                        continue
                    content = resp.json().get("message", {}).get("content", "").strip()
                    try:
                        parsed = json.loads(content)
                    except Exception:
                        continue
                    r["label_status"] = "teacher_labeled"
                    r["target_json"] = json.dumps(parsed, ensure_ascii=False)
                    existing_rows.append({
                        "task": task,
                        "source_split": r["source_split"],
                        "seq_id": r["seq_id"],
                        "symbol": r["symbol"],
                        "source_ref": r["source_ref"],
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": r["target_json"]},
                        ],
                    })
                    existing_ids.add(r["seq_id"])
                    labeled_now += 1

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in existing_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = list(review_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["labeled_train_rows"] = len(existing_rows)
    by_task_labeled: dict[str, int] = {}
    for row in existing_rows:
        by_task_labeled[row["task"]] = by_task_labeled.get(row["task"], 0) + 1
    manifest["tasks_labeled"] = by_task_labeled
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
