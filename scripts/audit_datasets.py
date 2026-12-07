"""Comprehensive pre-training audit for gemma-stock-market-expert datasets."""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from build_distress_slice import _load_holdout_ids


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ds = Path(__file__).resolve().parent.parent / "datasets"
    ms_research = Path(r"c:\Users\vaibh\Downloads\Projects\Market-Scanner\data\research")
    holdout_ids = _load_holdout_ids(ms_research)

    train_rows = _load_jsonl(ds / "train.jsonl")
    val_rows = _load_jsonl(ds / "validation.jsonl")
    regime_eval = _load_jsonl(ds / "regime_holdout_eval.jsonl")
    regime_meta = json.loads((ds / "regime_holdout_symbols.json").read_text(encoding="utf-8")) if (ds / "regime_holdout_symbols.json").exists() else {}

    eval_syms = set()
    for v in regime_meta.get("eval_symbols", {}).values():
        eval_syms.update(v)

    train_ids = {r["seq_id"] for r in train_rows}
    val_ids = {r["seq_id"] for r in val_rows}
    eval_ids = {r["seq_id"] for r in regime_eval}

    # Verify bundle_seq_ids don't overlap finding27 holdouts either
    bundle_holdout_hits = 0
    for r in train_rows + val_rows + regime_eval:
        for bsid in r.get("bundle_seq_ids", []):
            if str(bsid) in holdout_ids:
                bundle_holdout_hits += 1

    regime_train_syms = {r["symbol"] for r in train_rows + val_rows if r.get("task") == "stock_regime_v1"}

    missing_images = 0
    bad_json = 0
    task_counts = defaultdict(lambda: {"train": 0, "val": 0, "with_img": 0})
    prompt_lens: list[int] = []
    answer_lens: list[int] = []

    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for r in rows:
            t = r["task"]
            task_counts[t][split_name] += 1
            imgs = r.get("image_paths") or []
            if imgs:
                task_counts[t]["with_img"] += 1
            for rel in imgs:
                p = ds / rel
                if not p.exists() or p.stat().st_size == 0:
                    missing_images += 1
            msgs = r.get("messages") or []
            if len(msgs) != 2:
                bad_json += 1
                continue
            prompt_lens.append(len(msgs[0].get("content", "")))
            ans = msgs[1].get("content", "")
            answer_lens.append(len(ans))
            try:
                parsed = json.loads(ans)
                if not isinstance(parsed, dict):
                    bad_json += 1
            except Exception:
                bad_json += 1

    # Cohort separation sanity check on stock_regime_v1
    cohort_stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "cats": Counter(), "risk": [], "cat_score": [], "conf": []})
    for r in [x for x in train_rows + val_rows + regime_eval if x.get("task") == "stock_regime_v1"]:
        c = r.get("cohort", "unknown")
        try:
            ans = json.loads(r["messages"][1]["content"])
        except Exception:
            continue
        cohort_stats[c]["n"] += 1
        cohort_stats[c]["cats"][ans.get("pattern_category", "?")] += 1
        cohort_stats[c]["risk"].append(float(ans.get("risk_score", 0)))
        cohort_stats[c]["cat_score"].append(float(ans.get("catalyst_score", 0)))
        cohort_stats[c]["conf"].append(float(ans.get("confidence", 0)))

    regime_summary = {
        c: {
            "n": v["n"],
            "mean_risk_score": round(statistics.mean(v["risk"]), 1) if v["risk"] else 0,
            "mean_catalyst_score": round(statistics.mean(v["cat_score"]), 1) if v["cat_score"] else 0,
            "mean_confidence": round(statistics.mean(v["conf"]), 2) if v["conf"] else 0,
            "categories": dict(v["cats"]),
        }
        for c, v in cohort_stats.items()
    }

    report = {
        "counts": {"train": len(train_rows), "validation": len(val_rows), "regime_holdout_eval": len(regime_eval)},
        "leakage_checks": {
            "train_val_seq_overlap": len(train_ids & val_ids),
            "finding27_holdout_overlap": len((train_ids | val_ids | eval_ids) & holdout_ids),
            "bundle_finding27_overlap": bundle_holdout_hits,
            "regime_eval_symbol_overlap_with_regime_train": len(regime_train_syms & eval_syms),
        },
        "integrity_checks": {
            "missing_or_empty_images": missing_images,
            "invalid_or_non_dict_json_answers": bad_json,
            "prompt_chars_p50_p95_max": (
                sorted(prompt_lens)[len(prompt_lens) // 2] if prompt_lens else 0,
                sorted(prompt_lens)[int(len(prompt_lens) * 0.95)] if prompt_lens else 0,
                max(prompt_lens) if prompt_lens else 0,
            ),
            "answer_chars_p50_p95_max": (
                sorted(answer_lens)[len(answer_lens) // 2] if answer_lens else 0,
                sorted(answer_lens)[int(len(answer_lens) * 0.95)] if answer_lens else 0,
                max(answer_lens) if answer_lens else 0,
            ),
        },
        "by_task": dict(sorted(task_counts.items())),
        "stock_regime_v1_cohort_separation": regime_summary,
    }
    print(json.dumps(report, indent=2))
    if any(v != 0 for v in report["leakage_checks"].values()) or missing_images or bad_json:
        sys.exit(2)


if __name__ == "__main__":
    main()
