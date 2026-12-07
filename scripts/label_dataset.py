"""Resumable multi-task dataset labeler for gemma-stock-market-expert.

1. Deterministically labels `conclude` and `smart_decision` rows from sqlite `fundamental` metrics.
2. Teacher-labels remaining `source_indexed` announcement rows using either:
   - Google AI Studio (`--teacher google --model gemini-4-hydrogen`, full PDF text + page 1 image), or
   - Local Ollama (`--teacher ollama --model hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M`).
3. Supports `--reset-teacher` to discard old teacher labels and start fresh from the 949 ground-truth rows.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import sqlite3
import sys
import time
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


def _load_full_text(ds_dir: Path, seq_id: str, pg_text: str) -> str:
    pdf_path = ds_dir / "raw" / "pg_pdfs" / f"{seq_id}.pdf"
    if pdf_path.exists():
        try:
            import pypdf

            reader = pypdf.PdfReader(str(pdf_path))
            extracted = "\n\n".join((p.extract_text() or "") for p in reader.pages[:8]).strip()
            if len(extracted) > len(pg_text or ""):
                return extracted[:10000]
        except Exception:
            pass
    return (pg_text or "")[:10000]


def _call_google(model: str, api_key: str, prompt: str, schema: dict, img_paths: list[Path]) -> dict | None:
    import requests

    parts: list[dict] = [{"text": prompt}]
    for img_path in img_paths[:2]:
        if img_path.exists():
            parts.append({
                "inlineData": {
                    "mimeType": "image/png",
                    "data": base64.b64encode(img_path.read_bytes()).decode("ascii"),
                }
            })
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
            "temperature": 0.0,
        },
    }
    for attempt in range(4):
        try:
            resp = requests.post(url, headers={"x-goog-api-key": api_key}, json=payload, timeout=120)
            if resp.status_code in (429, 500, 502, 503):
                time.sleep(min(30, 3 * (2 ** attempt)))
                continue
            if not resp.ok:
                return None
            cands = resp.json().get("candidates") or []
            if not cands:
                return None
            txt = cands[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
            return json.loads(txt)
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def _call_openrouter(model: str, api_key: str, prompt: str, schema: dict, img_paths: list[Path]) -> dict | None:
    import requests

    content: list[dict] = [{"type": "text", "text": prompt + "\n\nReturn valid JSON matching this schema:\n" + json.dumps(schema)}]
    for img_path in img_paths[:2]:
        if img_path.exists():
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/maxh8086/gemma-stock-market-expert",
        "X-Title": "gemma-stock-market-expert",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    for attempt in range(4):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code in (429, 500, 502, 503):
                time.sleep(min(30, 3 * (2 ** attempt)))
                continue
            if not resp.ok:
                # Fallback to text-only if the selected model rejects image_url parts
                if resp.status_code == 400 and len(content) > 1:
                    payload["messages"] = [{"role": "user", "content": content[0]["text"]}]
                    content = [content[0]]
                    continue
                return None
            txt = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
            if txt.startswith("```"):
                txt = txt.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            return json.loads(txt)
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def _call_ollama(model: str, prompt: str, schema: dict, img_path: Path | None) -> dict | None:
    import requests

    msg: dict = {"role": "user", "content": prompt}
    if img_path is not None and img_path.exists():
        msg["images"] = [base64.b64encode(img_path.read_bytes()).decode("ascii")]
    payload = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "think": False,
        "options": {"num_gpu": 99, "temperature": 0.0},
        "format": schema,
    }
    try:
        resp = requests.post("http://127.0.0.1:11434/api/chat", json=payload, timeout=120)
        if not resp.ok:
            return None
        content = resp.json().get("message", {}).get("content", "").strip()
        return json.loads(content)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Label multi-task rows and update train_multitask.jsonl.")
    parser.add_argument("--market-scanner-dir", default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner")
    parser.add_argument("--datasets-dir", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    parser.add_argument("--teacher", choices=["google", "openrouter", "ollama"], default="google")
    parser.add_argument("--model", default="gemini-4-hydrogen")
    parser.add_argument("--pace", type=float, default=1.5, help="Seconds to sleep between API calls")
    parser.add_argument("--batch-size", type=int, default=1, help="Group N filings of same task per OpenRouter request")
    parser.add_argument("--out-suffix", default="", help="Optional suffix for fresh output files (e.g. _nemotron_v2)")
    parser.add_argument("--teacher-limit", type=int, default=0, help="Max source_indexed rows to teacher-label")
    parser.add_argument("--reset-teacher", action="store_true", help="Discard old teacher_labeled rows and keep only ground_truth")
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    ds_dir = Path(args.datasets_dir)
    img_dir = ds_dir / "images"
    src_jsonl = ds_dir / "train_multitask.jsonl"
    src_csv = ds_dir / "dataset_review.csv"
    src_manifest = ds_dir / "manifest.json"
    suf = args.out_suffix
    jsonl_path = ds_dir / f"train_multitask{suf}.jsonl"
    csv_path = ds_dir / f"dataset_review{suf}.csv"
    manifest_path = ds_dir / f"manifest{suf}.json"

    read_csv = csv_path if (suf and csv_path.exists()) else src_csv
    read_jsonl = jsonl_path if (suf and jsonl_path.exists()) else src_jsonl
    read_manifest = manifest_path if (suf and manifest_path.exists()) else src_manifest

    with read_csv.open("r", encoding="utf-8", newline="") as f:
        review_rows = list(csv.DictReader(f))

    if args.reset_teacher:
        gt_ids = {r["seq_id"] for r in review_rows if r.get("label_status") == "ground_truth"}
        existing_rows = [
            json.loads(line) for line in read_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["seq_id"] in gt_ids
        ]
        for r in review_rows:
            if r.get("label_status") != "ground_truth":
                r["label_status"] = "source_indexed"
                r["target_json"] = ""
        print(f"Reset old teacher labels; kept {len(existing_rows)} ground_truth rows", flush=True)
    else:
        existing_rows = [json.loads(line) for line in read_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

    existing_ids = {r["seq_id"] for r in existing_rows}

    # Ensure ground-truth rows have image_paths if PNGs exist
    for r in existing_rows:
        imgs = [f"images/{p.name}" for p in sorted(img_dir.glob(f"{r['seq_id']}_p*.png"))]
        if imgs:
            r["image_paths"] = imgs

    new_rows = _build_fundamental_rows(review_rows, ms_dir / "data" / "research", existing_ids)
    existing_rows.extend(new_rows)

    def _flush_outputs() -> None:
        with jsonl_path.open("w", encoding="utf-8") as f:
            for row in existing_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        fieldnames = list(review_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(review_rows)
        manifest = json.loads(read_manifest.read_text(encoding="utf-8"))
        manifest["total_indexed_rows"] = len(review_rows)
        by_task_indexed: dict[str, int] = {}
        for row in review_rows:
            by_task_indexed[row["task"]] = by_task_indexed.get(row["task"], 0) + 1
        manifest["tasks_indexed"] = by_task_indexed
        manifest["labeled_train_rows"] = len(existing_rows)
        by_task_labeled: dict[str, int] = {}
        for row in existing_rows:
            by_task_labeled[row["task"]] = by_task_labeled.get(row["task"], 0) + 1
        manifest["tasks_labeled"] = by_task_labeled
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _flush_outputs()

    if args.teacher_limit > 0:
        sys.path.insert(0, str(ms_dir))
        from dotenv import load_dotenv
        load_dotenv(ms_dir / ".env")
        from scanner.llm import PROMPTS, SCHEMAS, TEXT_SLOT
        from scanner.pg.db import connect

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        or_key = os.environ.get("OPENROUTER_API_KEY") or ""
        if args.teacher == "google" and not api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY must be set for --teacher google")
        if args.teacher == "openrouter" and not or_key:
            raise RuntimeError("OPENROUTER_API_KEY must be set for --teacher openrouter")

        labeled_now = 0
        with connect() as conn:
            with conn.cursor() as cur:
                if args.teacher == "openrouter" and args.batch_size > 1:
                    pending = [
                        r for r in review_rows
                        if r["label_status"] == "source_indexed"
                        and r["seq_id"] not in existing_ids
                        and (r["task"] in TASK_SCHEMAS or r["task"] == "order_v1")
                    ][: args.teacher_limit]
                    # Group into chunks of batch_size within the same task
                    by_task: dict[str, list[dict]] = {}
                    for r in pending:
                        by_task.setdefault(r["task"], []).append(r)

                    for task, items in by_task.items():
                        for start in range(0, len(items), args.batch_size):
                            chunk = items[start : start + args.batch_size]
                            prepared = []
                            for r in chunk:
                                cur.execute("SELECT attchmnt_text FROM announcements WHERE seq_id=%s LIMIT 1", (r["seq_id"],))
                                pg_row = cur.fetchone()
                                pg_text = pg_row["attchmnt_text"] if pg_row and pg_row["attchmnt_text"] else ""
                                text = _load_full_text(ds_dir, r["seq_id"], pg_text)[:3500]
                                if text.strip():
                                    prepared.append((r, text))
                            if not prepared:
                                continue
                            schema = SCHEMAS["order_v1"] if task == "order_v1" else TASK_SCHEMAS[task]
                            batch_prompt = (
                                f"Extract structured JSON for task={task} for EACH filing below. "
                                f"Return a JSON object {{\"results\": [...]}} where each item has \"seq_id\" plus all fields required by this schema:\n"
                                f"{json.dumps(schema)}\n\n"
                                + "\n\n".join(
                                    f"=== FILING seq_id={r['seq_id']} symbol={r['symbol']} ===\n{txt}"
                                    for r, txt in prepared
                                )
                            )
                            resp_obj = _call_openrouter(args.model, or_key, batch_prompt, {"type": "object", "properties": {"results": {"type": "array"}}}, [])
                            results = (resp_obj or {}).get("results") if isinstance(resp_obj, dict) else None
                            by_seq = {str(x.get("seq_id")): x for x in (results or []) if isinstance(x, dict) and x.get("seq_id")}
                            for r, txt in prepared:
                                parsed = by_seq.get(r["seq_id"])
                                if not isinstance(parsed, dict):
                                    continue
                                parsed.pop("seq_id", None)
                                single_prompt = (
                                    PROMPTS["order_v1"].replace(TEXT_SLOT, txt)
                                    if task == "order_v1"
                                    else f"Extract structured JSON for task={task} from this Indian exchange filing ({r['symbol']}):\n\n{txt}"
                                )
                                imgs = [f"images/{p.name}" for p in sorted(img_dir.glob(f"{r['seq_id']}_p*.png"))]
                                r["label_status"] = f"teacher_{args.model}"
                                r["target_json"] = json.dumps(parsed, ensure_ascii=False)
                                row_obj = {
                                    "task": task,
                                    "source_split": r["source_split"],
                                    "seq_id": r["seq_id"],
                                    "symbol": r["symbol"],
                                    "source_ref": r["source_ref"],
                                    "messages": [
                                        {"role": "user", "content": single_prompt},
                                        {"role": "assistant", "content": r["target_json"]},
                                    ],
                                }
                                if imgs:
                                    row_obj["image_paths"] = imgs
                                existing_rows.append(row_obj)
                                existing_ids.add(r["seq_id"])
                                labeled_now += 1
                            _flush_outputs()
                            print(f"  [{args.model} batch labeled_now={labeled_now}/{args.teacher_limit}] total_labeled={len(existing_rows)} ({task})", flush=True)
                            if args.pace > 0:
                                time.sleep(args.pace)
                else:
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
                        pg_text = pg_row["attchmnt_text"] if pg_row and pg_row["attchmnt_text"] else ""
                        text = _load_full_text(ds_dir, r["seq_id"], pg_text)
                        if not text.strip():
                            continue
                        if task == "order_v1":
                            prompt = PROMPTS["order_v1"].replace(TEXT_SLOT, text)
                            fmt = SCHEMAS["order_v1"]
                        else:
                            prompt = f"Extract structured JSON for task={task} from this Indian exchange filing ({r['symbol']}):\n\n{text}"
                            fmt = TASK_SCHEMAS[task]

                        imgs = [f"images/{p.name}" for p in sorted(img_dir.glob(f"{r['seq_id']}_p*.png"))]
                        img_full_paths = [ds_dir / p for p in imgs[:2]]

                        if args.teacher == "google":
                            parsed = _call_google(args.model, api_key, prompt, fmt, img_full_paths)
                        elif args.teacher == "openrouter":
                            parsed = _call_openrouter(args.model, or_key, prompt, fmt, img_full_paths)
                        else:
                            parsed = _call_ollama(args.model, prompt, fmt, img_full_paths[0] if img_full_paths else None)

                        if not isinstance(parsed, dict):
                            continue

                        r["label_status"] = f"teacher_{args.model}"
                        r["target_json"] = json.dumps(parsed, ensure_ascii=False)
                        row_obj = {
                            "task": task,
                            "source_split": r["source_split"],
                            "seq_id": r["seq_id"],
                            "symbol": r["symbol"],
                            "source_ref": r["source_ref"],
                            "messages": [
                                {"role": "user", "content": prompt},
                                {"role": "assistant", "content": r["target_json"]},
                            ],
                        }
                        if imgs:
                            row_obj["image_paths"] = imgs
                        existing_rows.append(row_obj)
                        existing_ids.add(r["seq_id"])
                        labeled_now += 1
                        if labeled_now % 5 == 0:
                            _flush_outputs()
                            print(f"  [{args.model} {labeled_now}/{args.teacher_limit}] total_labeled={len(existing_rows)} ({task} {r['symbol']})", flush=True)
                        if args.pace > 0:
                            time.sleep(args.pace)

        _flush_outputs()

    print(json.dumps(json.loads(manifest_path.read_text(encoding="utf-8")), indent=2), flush=True)


if __name__ == "__main__":
    main()
