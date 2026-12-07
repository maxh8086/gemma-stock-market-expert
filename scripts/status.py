"""Print live dataset build & teacher labeling progress across all slices."""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import requests


def main() -> None:
    ds = Path(__file__).resolve().parent.parent / "datasets"
    rev_path = ds / "dataset_review_nemotron_v2.csv"
    multi_path = ds / "multibagger_review.csv"
    reg_train = ds / "regime_train.jsonl"
    reg_eval = ds / "regime_holdout_eval.jsonl"
    img_dir = ds / "images"

    print(f"=== {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
    if rev_path.exists():
        with rev_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        by_status = Counter(r.get("label_status", "") for r in rows)
        done = sum(v for k, v in by_status.items() if k != "source_indexed")
        print(f"Main + Distress CSV : {done} / {len(rows)} labeled (pending={by_status.get('source_indexed', 0)})")
        by_task_done = Counter(r["task"] for r in rows if r.get("label_status") != "source_indexed")
        by_task_tot = Counter(r["task"] for r in rows)
        for t in sorted(by_task_tot):
            print(f"  {t:15s}: {by_task_done[t]:4d} / {by_task_tot[t]:4d}")

    if multi_path.exists():
        with multi_path.open(encoding="utf-8", newline="") as f:
            mrows = list(csv.DictReader(f))
        print(f"Multibagger queue   : {len(mrows)} rows ready to merge & label")

    rt = len(reg_train.read_text(encoding="utf-8").splitlines()) if reg_train.exists() else 0
    re_ = len(reg_eval.read_text(encoding="utf-8").splitlines()) if reg_eval.exists() else 0
    print(f"Regime experiment   : train={rt}, holdout_eval={re_} (target ~480 total)")
    if img_dir.exists():
        print(f"Rendered PDF pages  : {sum(1 for _ in img_dir.glob('*.png'))} PNGs")

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        try:
            r = requests.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"}, timeout=10)
            if r.ok:
                f = r.json().get("data", {}).get("free_model_daily_requests", {})
                print(f"OpenRouter free/day : {f.get('used')} used / {f.get('limit')} ({f.get('remaining')} remaining)")
        except Exception:
            pass


if __name__ == "__main__":
    main()
