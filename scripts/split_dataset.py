"""Stratified 90/10 train/validation splitter for gemma-stock-market-expert (zero holdout overlap)."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified 90/10 train.jsonl and validation.jsonl.")
    parser.add_argument("--datasets-dir", default=str(Path(__file__).resolve().parent.parent / "datasets"))
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds_dir = Path(args.datasets_dir)
    src_path = ds_dir / "train_multitask.jsonl"
    rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    by_bucket: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for r in rows:
        by_bucket[(r["task"], bool(r.get("image_paths")))].append(r)

    rng = random.Random(args.seed)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "validation": 0, "train_with_images": 0, "val_with_images": 0})

    for (task, has_img), items in sorted(by_bucket.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * args.val_ratio))
        val_part = shuffled[:n_val]
        train_part = shuffled[n_val:]
        val_rows.extend(val_part)
        train_rows.extend(train_part)
        split_counts[task]["train"] += len(train_part)
        split_counts[task]["validation"] += len(val_part)
        if has_img:
            split_counts[task]["train_with_images"] += len(train_part)
            split_counts[task]["val_with_images"] += len(val_part)

    train_ids = {r["seq_id"] for r in train_rows}
    val_ids = {r["seq_id"] for r in val_rows}
    assert not (train_ids & val_ids), "Overlap between train and validation!"

    (ds_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (ds_dir / "validation.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8"
    )

    manifest_path = ds_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split_train_rows"] = len(train_rows)
    manifest["split_validation_rows"] = len(val_rows)
    manifest["split_by_task"] = split_counts
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Split complete: train={len(train_rows)} validation={len(val_rows)} (overlap=0)")
    print(json.dumps(split_counts, indent=2))


if __name__ == "__main__":
    main()
