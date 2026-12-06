"""Holdout-safe dataset builder for gemma-stock-market-expert."""
from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify holdout sets and inspect available training splits.")
    parser.add_argument(
        "--market-scanner-dir",
        default=r"c:\Users\vaibh\Downloads\Projects\Market-Scanner",
        help="Path to Market-Scanner checkout",
    )
    args = parser.parse_args()

    ms_dir = Path(args.market_scanner_dir)
    research_dir = ms_dir / "data" / "research"
    holdout_ids = _load_holdout_ids(research_dir)
    print(f"Holdout seq_ids (finding27d/e/f): {len(holdout_ids)}")

    for candidate in ("finding27", "finding27b", "finding27c", "gateverify"):
        cdir = research_dir / candidate
        if not cdir.exists():
            print(f"  {candidate}: missing")
            continue
        pdfs = list((cdir / "pdf").glob("*.pdf")) if (cdir / "pdf").exists() else []
        overlap = [p.stem for p in pdfs if p.stem in holdout_ids]
        print(f"  {candidate}: {len(pdfs)} PDFs, overlap_with_holdout={len(overlap)}")


if __name__ == "__main__":
    main()
