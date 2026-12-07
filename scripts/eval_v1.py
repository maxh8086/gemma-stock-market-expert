"""Automated LLMOps evaluation gate for Ollama models on unseen holdouts."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

from build_regime_experiment import REGIME_SCHEMA


def _git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    except Exception:
        return "unknown"


def _ollama_chat(model: str, prompt: str, schema: dict, timeout: int = 120) -> tuple[dict | None, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"num_gpu": 99, "temperature": 0.0},
        "format": schema,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post("http://127.0.0.1:11434/api/chat", json=payload, timeout=timeout)
        elapsed = time.perf_counter() - t0
        if not resp.ok:
            return None, elapsed
        content = (resp.json().get("message", {}).get("content") or "").strip()
        return json.loads(content), elapsed
    except Exception:
        return None, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLMOps evaluation gate on unseen-company regime holdout.")
    parser.add_argument("--model", required=True, help="Ollama model tag (e.g. gemma-stock-expert:v1.0-q4_k_m)")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on eval rows (0 = all 87)")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama base URL")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent.parent
    ds_dir = repo_dir / "datasets"
    eval_path = ds_dir / "regime_holdout_eval.jsonl"
    rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    valid_json = 0
    latencies: list[float] = []
    cohort_risk: dict[str, list[float]] = defaultdict(list)
    cohort_cat: dict[str, list[float]] = defaultdict(list)
    cat_matches = 0

    for idx, row in enumerate(rows, 1):
        prompt = row["messages"][0]["content"]
        ref = json.loads(row["messages"][1]["content"])
        pred, dt = _ollama_chat(args.model, prompt, REGIME_SCHEMA)
        if idx > 1:
            latencies.append(dt)
        if isinstance(pred, dict) and "pattern_category" in pred:
            valid_json += 1
            cohort = row.get("cohort", "unknown")
            cohort_risk[cohort].append(float(pred.get("risk_score", 0)))
            cohort_cat[cohort].append(float(pred.get("catalyst_score", 0)))
            if pred.get("pattern_category") == ref.get("pattern_category"):
                cat_matches += 1
        print(f"  [eval {idx}/{len(rows)}] {row['symbol']} ({row.get('cohort')}) dt={dt:.2f}s valid={isinstance(pred, dict)}", flush=True)

    schema_rate = valid_json / max(1, len(rows))
    mean_lat = statistics.mean(latencies) if latencies else 0.0
    dist_risk = statistics.mean(cohort_risk["distress"]) if cohort_risk["distress"] else 0.0
    multi_risk = statistics.mean(cohort_risk["multibagger"]) if cohort_risk["multibagger"] else 0.0

    receipt = {
        "model": args.model,
        "code_git_sha": _git_sha(repo_dir),
        "eval_rows": len(rows),
        "schema_valid_rate": round(schema_rate, 4),
        "teacher_category_agreement": round(cat_matches / max(1, len(rows)), 4),
        "warm_latency_avg_sec": round(mean_lat, 2),
        "cohort_mean_risk": {k: round(statistics.mean(v), 1) for k, v in cohort_risk.items()},
        "cohort_mean_catalyst": {k: round(statistics.mean(v), 1) for k, v in cohort_cat.items()},
        "gates": {
            "schema_valid_100pct": schema_rate == 1.0,
            "distress_higher_risk_than_multibagger": dist_risk > multi_risk,
            "warm_latency_le_5s": mean_lat <= 5.0,
        },
    }
    receipt["passed"] = all(receipt["gates"].values())

    eval_dir = repo_dir / "evals"
    eval_dir.mkdir(exist_ok=True)
    safe_tag = args.model.replace(":", "_").replace("/", "_")
    out_file = eval_dir / f"eval_{safe_tag}.json"
    out_file.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    if not receipt["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
