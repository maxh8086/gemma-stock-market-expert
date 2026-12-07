"""Build experimental `stock_regime_v1` max-context bundles with strict company-level holdout split."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import requests

from build_distress_slice import DISTRESS_SYMBOLS, _load_holdout_ids
from build_multibagger_slice import TOP_50_MULTIBAGGERS as MULTIBAGGER_SYMBOLS

NEUTRAL_CONTROL_SYMBOLS = [
    "TCS", "INFY", "HDFCBANK", "ITC", "HINDUNILVR", "MARUTI", "ASIANPAINT", "TITAN",
    "NESTLEIND", "ULTRACEMCO", "DRREDDY", "SUNPHARMA", "CIPLA", "BAJFINANCE", "KOTAKBANK",
    "AXISBANK", "ICICIBANK", "NTPC", "POWERGRID", "COALINDIA", "ONGC", "JSWSTEEL",
    "TATASTEEL", "GRASIM", "WIPRO", "TECHM", "HCLTECH", "BRITANNIA", "PIDILITIND", "HAVELLS",
]

REGIME_PROMPT_PREFIX = (
    "Classify the stock's current risk vs growth regime strictly from the as-of Indian exchange "
    "filings, credit ratings, promoter pledge, quarterly results, and financial ratios below. "
    "Return valid JSON matching the schema. Do not invent facts not present in the evidence; "
    "set confidence <= 0.45 if evidence is sparse or mixed.\n\n"
)

REGIME_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern_category": {
            "type": "string",
            "enum": [
                "distress_governance_risk",
                "turnaround_early_inflection",
                "high_growth_multibagger_setup",
                "steady_compounder",
                "insufficient_evidence",
            ],
        },
        "risk_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "catalyst_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "distress_signals": {"type": "array", "items": {"type": "string"}},
        "multibagger_catalysts": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "evidence_quotes": {"type": "array", "items": {"type": "string"}},
        "reasoning_summary": {"type": "string"},
    },
    "required": [
        "pattern_category",
        "risk_score",
        "catalyst_score",
        "distress_signals",
        "multibagger_catalysts",
        "confidence",
        "evidence_quotes",
        "reasoning_summary",
    ],
}


def _strip_json_fence(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _call_openrouter_regime_batch(model: str, api_key: str, prompts: list[str]) -> list[dict | None]:
    if not api_key or not prompts:
        return [None] * len(prompts)
    if len(prompts) == 1:
        full_prompt = (
            f"{prompts[0]}\n\n"
            f"Return STRICT JSON matching this JSON schema (no markdown fence):\n"
            f"{json.dumps(REGIME_SCHEMA)}"
        )
    else:
        joined = "\n\n".join(f"=== STOCK_BUNDLE {i + 1} ===\n{p}" for i, p in enumerate(prompts))
        full_prompt = (
            f"Process each of the {len(prompts)} independent Indian stock bundles below.\n"
            f"Return STRICT JSON as an array of {len(prompts)} objects (no markdown fence), "
            f"in exact input order, where each element matches this schema:\n"
            f"{json.dumps(REGIME_SCHEMA)}\n\n{joined}"
        )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": full_prompt}],
        "temperature": 0.0,
        "max_tokens": 2500 * len(prompts),
        "reasoning": {"enabled": False},
    }
    for attempt in range(4):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=90,
            )
            if resp.status_code in (429, 502, 503):
                time.sleep(min(20, 2 ** attempt + 2))
                continue
            if not resp.ok:
                print(f"  [regime warn] HTTP {resp.status_code}: {resp.text[:180]}", flush=True)
                return [None] * len(prompts)
            msg_obj = resp.json()["choices"][0]["message"]
            raw_txt = (msg_obj.get("content") or "").strip()
            if not raw_txt:
                print("  [regime warn] empty content from model", flush=True)
                return [None] * len(prompts)
            parsed = json.loads(_strip_json_fence(raw_txt))
            if len(prompts) == 1:
                return [parsed if isinstance(parsed, dict) else None]
            if isinstance(parsed, list) and len(parsed) == len(prompts):
                return [x if isinstance(x, dict) else None for x in parsed]
            return [None] * len(prompts)
        except Exception as exc:
            print(f"  [regime warn] attempt {attempt + 1} err: {exc}", flush=True)
            time.sleep(1.5)
    return [None] * len(prompts)


def _fmt_ratios(raw_ratios: object) -> str:
    if not raw_ratios:
        return "None"
    if isinstance(raw_ratios, str):
        try:
            raw_ratios = json.loads(raw_ratios)
        except Exception:
            return raw_ratios[:400]
    if isinstance(raw_ratios, dict):
        items = [f"{k}={v}" for k, v in list(raw_ratios.items())[:18] if v not in (None, "")]
        return ", ".join(items) or "None"
    return str(raw_ratios)[:400]


def _build_bundle_text(
    symbol: str,
    window_idx: int,
    filings: list[dict],
    sector: str | None,
    snap: dict | None,
    pledges: list[dict],
    ratings: list[dict],
    results: list[dict],
) -> str:
    lines = [
        f"Symbol: {symbol} | Sector: {sector or 'Unknown'}",
        f"Window: {window_idx + 1} ({filings[0]['sort_date']} to {filings[-1]['sort_date']})",
    ]
    if snap:
        lines.append(
            f"Fundamentals: promoter_holding_pct={snap.get('promoter_holding_pct')}, "
            f"pledge_pct={snap.get('pledge_pct') or snap.get('screener_pledge_pct')}, "
            f"ratios=[{_fmt_ratios(snap.get('key_ratios'))}]"
        )
    if pledges:
        p_str = "; ".join(
            f"{p.get('quarter_end')}: pledged={p.get('perc_promoter_shares')}% of promoter "
            f"({p.get('perc_total_shares')}% total)"
            for p in pledges
        )
        lines.append(f"Promoter Pledge History: {p_str}")
    if ratings:
        r_str = "; ".join(
            f"{r.get('rated_on')} {r.get('agency')} {r.get('instrument')}: {r.get('rating')} "
            f"(earlier={r.get('rating_earlier')}, action={r.get('action')}, outlook={r.get('outlook')})"
            for r in ratings
        )
        lines.append(f"Credit Ratings: {r_str}")
    if results:
        q_str = "; ".join(
            f"{q.get('period_end')} ({q.get('period_type')}/{q.get('basis')}): "
            f"rev={q.get('revenue')}, pbt={q.get('pbt')}, pat={q.get('pat')}, audited={q.get('audited')}"
            for q in results
        )
        lines.append(f"Exchange Financial Results: {q_str}")

    lines.append(f"Filings in bundle ({len(filings)}):")
    for i, f in enumerate(filings, 1):
        txt = re.sub(r"\s+", " ", (f.get("attchmnt_text") or "").strip())[:1600]
        lines.append(
            f"\n[{i}] Date={f['sort_date']} | Seq={f['seq_id']} | Desc={f.get('desc') or ''}\n"
            f"Text: {txt}"
        )
    return REGIME_PROMPT_PREFIX + "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build max-data stock_regime_v1 train + company-holdout eval datasets.")
    parser.add_argument("--market-scanner-dir", default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner")
    parser.add_argument("--datasets-dir", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    parser.add_argument("--model", default="nvidia/nemotron-3-ultra-550b-a55b:free")
    parser.add_argument("--pace", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--windows-per-symbol", type=int, default=3)
    parser.add_argument("--filings-per-window", type=int, default=6)
    parser.add_argument("--skip-label", action="store_true", help="Only build unlabeled bundles first")
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    ds_dir = Path(args.datasets_dir)
    sys.path.insert(0, str(ms_dir))
    from dotenv import load_dotenv
    load_dotenv(ms_dir / ".env")
    from scanner.pg.db import connect

    holdout_ids = _load_holdout_ids(ms_dir / "data" / "research")
    rng = random.Random(args.seed)

    distress_set = list(dict.fromkeys(DISTRESS_SYMBOLS))
    multibagger_only = [s for s in dict.fromkeys(MULTIBAGGER_SYMBOLS) if s not in set(distress_set)]
    neutral_only = [s for s in dict.fromkeys(NEUTRAL_CONTROL_SYMBOLS) if s not in set(distress_set) and s not in set(multibagger_only)]

    def _split_cohort(syms: list[str], n_eval: int) -> tuple[list[str], list[str]]:
        shuffled = list(syms)
        rng.shuffle(shuffled)
        return shuffled[n_eval:], shuffled[:n_eval]

    dist_train, dist_eval = _split_cohort(distress_set, 8)
    multi_train, multi_eval = _split_cohort(multibagger_only, 14)
    neut_train, neut_eval = _split_cohort(neutral_only, 8)

    cohort_map: dict[str, tuple[str, str]] = {}
    for s in dist_train:
        cohort_map[s] = ("distress", "train")
    for s in dist_eval:
        cohort_map[s] = ("distress", "eval")
    for s in multi_train:
        cohort_map[s] = ("multibagger", "train")
    for s in multi_eval:
        cohort_map[s] = ("multibagger", "eval")
    for s in neut_train:
        cohort_map[s] = ("neutral", "train")
    for s in neut_eval:
        cohort_map[s] = ("neutral", "eval")

    eval_meta = {
        "eval_symbols": {"distress": dist_eval, "multibagger": multi_eval, "neutral": neut_eval},
        "train_counts": {"distress": len(dist_train), "multibagger": len(multi_train), "neutral": len(neut_train)},
    }
    (ds_dir / "regime_holdout_symbols.json").write_text(json.dumps(eval_meta, indent=2), encoding="utf-8")

    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    train_out_path = ds_dir / "regime_train.jsonl"
    eval_out_path = ds_dir / "regime_holdout_eval.jsonl"

    existing_keys: set[str] = set()
    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    for p, target_list in ((train_out_path, train_rows), (eval_out_path, eval_rows)):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    target_list.append(obj)
                    existing_keys.add(obj["seq_id"])

    def _flush() -> None:
        train_out_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8"
        )
        eval_out_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_rows), encoding="utf-8"
        )

    pending: list[tuple[str, str, str, int, str, list[str], str]] = []
    with connect() as conn:
        with conn.cursor() as cur:
            for sym, (cohort, split_kind) in cohort_map.items():
                cur.execute(
                    "SELECT COALESCE(screener_sector, upstox_sector, nse_industry) AS sector, "
                    "COALESCE(screener_industry, sub_sector, nse_basic_industry) AS industry "
                    "FROM symbol_sector WHERE symbol=%s LIMIT 1",
                    (sym,),
                )
                sec_row = cur.fetchone()
                sector = f"{sec_row.get('sector') or ''} / {sec_row.get('industry') or ''}".strip(" /") if sec_row else None

                cur.execute(
                    "SELECT key_ratios, promoter_holding_pct, pledge_pct, screener_pledge_pct "
                    "FROM fund_snapshot WHERE symbol=%s LIMIT 1",
                    (sym,),
                )
                snap = cur.fetchone()

                cur.execute(
                    "SELECT quarter_end::text AS quarter_end, perc_promoter_shares, perc_total_shares "
                    "FROM promoter_pledge WHERE symbol=%s ORDER BY quarter_end DESC LIMIT 3",
                    (sym,),
                )
                pledges = list(cur.fetchall())

                cur.execute(
                    "SELECT period_end::text AS period_end, period_type, basis, revenue, pbt, pat, audited "
                    "FROM exchange_results WHERE symbol=%s ORDER BY period_end DESC LIMIT 4",
                    (sym,),
                )
                results = list(cur.fetchall())

                cur.execute(
                    "SELECT DISTINCT isin FROM announcements WHERE symbol=%s AND isin IS NOT NULL LIMIT 1",
                    (sym,),
                )
                isin_row = cur.fetchone()
                ratings: list[dict] = []
                if isin_row and isin_row.get("isin"):
                    cur.execute(
                        "SELECT rated_on::text AS rated_on, agency, instrument, rating, rating_earlier, action, outlook "
                        "FROM credit_ratings WHERE isin=%s ORDER BY rated_on DESC LIMIT 4",
                        (isin_row["isin"],),
                    )
                    ratings = list(cur.fetchall())

                cur.execute(
                    """
                    SELECT seq_id, sort_date::text AS sort_date, "desc", attchmnt_text
                    FROM announcements
                    WHERE symbol=%s AND COALESCE(LENGTH(attchmnt_text), 0) >= 80
                    ORDER BY sort_date DESC
                    LIMIT 120
                    """,
                    (sym,),
                )
                all_filings = [f for f in cur.fetchall() if str(f["seq_id"]) not in holdout_ids]
                if len(all_filings) < 3:
                    continue

                all_filings.reverse()
                n = len(all_filings)
                w_size = min(args.filings_per_window, n)
                windows: list[list[dict]] = []
                if args.windows_per_symbol == 1 or n <= w_size:
                    windows.append(all_filings[-w_size:])
                else:
                    n_win = min(args.windows_per_symbol, max(1, n // max(3, w_size // 2)))
                    step = max(w_size, n // n_win)
                    for idx in range(n_win):
                        end = min(n, (idx + 1) * step) if idx < n_win - 1 else n
                        start = max(0, end - w_size)
                        windows.append(all_filings[start:end])

                for w_idx, w_filings in enumerate(windows):
                    bundle_id = f"regime_{sym}_w{w_idx}"
                    if bundle_id in existing_keys:
                        continue
                    prompt = _build_bundle_text(sym, w_idx, w_filings, sector, snap, pledges, ratings, results)
                    pending.append((sym, cohort, split_kind, w_idx, bundle_id, [str(f["seq_id"]) for f in w_filings], prompt))

    print(f"Prepared {len(pending)} new stock_regime_v1 max-data bundles (already saved={len(existing_keys)})", flush=True)
    if args.skip_label:
        return
    bs = max(1, args.batch_size)
    for start in range(0, len(pending), bs):
        chunk = pending[start : start + bs]
        if args.skip_label:
            results_parsed = [None] * len(chunk)
        else:
            results_parsed = _call_openrouter_regime_batch(args.model, or_key, [c[6] for c in chunk])
            if not any(isinstance(x, dict) for x in results_parsed) and len(chunk) > 1:
                results_parsed = [_call_openrouter_regime_batch(args.model, or_key, [c[6]])[0] for c in chunk]

        for (sym, cohort, split_kind, w_idx, bundle_id, seq_ids, prompt), parsed in zip(chunk, results_parsed):
            if not args.skip_label and not isinstance(parsed, dict):
                continue
            row_obj = {
                "task": "stock_regime_v1",
                "source_split": f"regime_{cohort}_{split_kind}",
                "seq_id": bundle_id,
                "symbol": sym,
                "cohort": cohort,
                "bundle_seq_ids": seq_ids,
                "source_ref": f"regime/{cohort}/{sym}/w{w_idx}",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False) if parsed else ""},
                ],
            }
            if split_kind == "eval":
                eval_rows.append(row_obj)
            else:
                train_rows.append(row_obj)
            existing_keys.add(bundle_id)
        _flush()
        print(f"  [regime batch {min(start + bs, len(pending))}/{len(pending)}] train={len(train_rows)} eval={len(eval_rows)}", flush=True)
        if not args.skip_label and args.pace > 0:
            time.sleep(args.pace)

    _flush()
    print(json.dumps({"train_regime_rows": len(train_rows), "eval_regime_rows": len(eval_rows)}, indent=2))


if __name__ == "__main__":
    main()
