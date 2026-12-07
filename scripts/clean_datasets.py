"""Clean, normalize, merge, and promote v0.2.2 datasets before train/validation splitting."""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import pymupdf
from PIL import Image


def _strip_fffd_obj(obj: object) -> object:
    if isinstance(obj, str):
        return obj.replace("\ufffd", "")
    if isinstance(obj, list):
        return [_strip_fffd_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_fffd_obj(v) for k, v in obj.items()}
    return obj


def _fix_corrupt_png(ds: Path, rel_path: str) -> bool:
    """Re-render a 0-byte or corrupt PNG from its source PDF; return True if now valid."""
    target = ds / rel_path
    seq_id = target.stem.split("_p")[0]
    page_num = int(target.stem.split("_p")[1]) - 1
    pdfs = list((ds / "raw").rglob(f"*{seq_id}*.pdf"))
    if not pdfs:
        target.unlink(missing_ok=True)
        return False
    try:
        doc = pymupdf.open(pdfs[0])
        if 0 <= page_num < len(doc):
            pix = doc[page_num].get_pixmap(dpi=150)
            pix.save(str(target))
            with Image.open(target) as im:
                im.verify()
            if target.stat().st_size > 0:
                return True
    except Exception:
        pass
    target.unlink(missing_ok=True)
    return False


def _load_symbol_map(ms_dir: Path, seq_ids: list[str]) -> dict[str, str]:
    if not seq_ids:
        return {}
    sys.path.insert(0, str(ms_dir))
    from dotenv import load_dotenv
    load_dotenv(ms_dir / ".env")
    from scanner.pg.db import connect

    mapping: dict[str, str] = {}
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT seq_id::text AS seq_id, symbol FROM announcements WHERE seq_id::text = ANY(%s)", (seq_ids,))
            for r in cur.fetchall():
                if r.get("symbol"):
                    mapping[str(r["seq_id"])] = str(r["symbol"])
    return mapping


def _clean_rows(rows: list[dict], ds: Path, sym_map: dict[str, str]) -> tuple[list[dict], dict[str, int]]:
    stats = {"fixed_pngs": 0, "dropped_png_refs": 0, "fixed_concall_tone": 0, "stripped_fffd": 0, "backfilled_symbol": 0}
    cleaned: list[dict] = []
    for r in rows:
        sid = str(r.get("seq_id") or "")
        if not (r.get("symbol") or "").strip() and sid in sym_map:
            r["symbol"] = sym_map[sid]
            stats["backfilled_symbol"] += 1

        if r.get("image_paths"):
            valid_imgs: list[str] = []
            for rel in r["image_paths"]:
                p = ds / rel
                ok = False
                if p.exists() and p.stat().st_size > 0:
                    try:
                        with Image.open(p) as im:
                            im.verify()
                        ok = True
                    except Exception:
                        ok = False
                if not ok:
                    if _fix_corrupt_png(ds, rel):
                        stats["fixed_pngs"] += 1
                        ok = True
                    else:
                        stats["dropped_png_refs"] += 1
                if ok:
                    valid_imgs.append(rel)
            r["image_paths"] = valid_imgs

        msgs = r.get("messages") or []
        if len(msgs) == 2:
            p_txt = msgs[0].get("content", "")
            if "\ufffd" in p_txt:
                msgs[0]["content"] = p_txt.replace("\ufffd", "")
                stats["stripped_fffd"] += 1
            a_raw = msgs[1].get("content", "")
            ans = json.loads(a_raw)
            if "\ufffd" in a_raw:
                ans = _strip_fffd_obj(ans)
                stats["stripped_fffd"] += 1
            if r.get("task") == "concall_v1" and isinstance(ans, dict) and ans.get("management_tone") == "bullish":
                ans["management_tone"] = "positive"
                stats["fixed_concall_tone"] += 1
            msgs[1]["content"] = json.dumps(ans, ensure_ascii=False)
        cleaned.append(r)
    return cleaned, stats


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ds = root / "datasets"
    ms_dir = Path(r"c:\Users\vaibh\Downloads\Projects\Market-Scanner")

    v2_rows = [json.loads(l) for l in (ds / "train_multitask_nemotron_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    reg_train = [json.loads(l) for l in (ds / "regime_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    reg_eval = [json.loads(l) for l in (ds / "regime_holdout_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    missing_sym_ids = [str(r["seq_id"]) for r in v2_rows if not (r.get("symbol") or "").strip()]
    sym_map = _load_symbol_map(ms_dir, missing_sym_ids)

    v2_clean, st_v2 = _clean_rows(v2_rows, ds, sym_map)
    reg_t_clean, st_rt = _clean_rows(reg_train, ds, sym_map)
    reg_e_clean, st_re = _clean_rows(reg_eval, ds, sym_map)

    (ds / "train_multitask_nemotron_v2.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v2_clean), encoding="utf-8"
    )
    (ds / "regime_train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reg_t_clean), encoding="utf-8"
    )
    (ds / "regime_holdout_eval.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reg_e_clean), encoding="utf-8"
    )

    merged = v2_clean + reg_t_clean
    (ds / "train_multitask.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8"
    )

    # Promote v2 CSV and manifest cleanly as canonical dataset_review.csv / manifest.json
    shutil.copy2(ds / "dataset_review_nemotron_v2.csv", ds / "dataset_review.csv")
    man = json.loads((ds / "manifest_nemotron_v2.json").read_text(encoding="utf-8"))
    man["labeled_train_rows"] = len(merged)
    man["tasks_labeled"]["stock_regime_v1"] = len(reg_t_clean)
    man["regime_holdout_eval_rows"] = len(reg_e_clean)
    (ds / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    print(json.dumps({
        "v2_clean_stats": st_v2,
        "regime_train_clean_stats": st_rt,
        "regime_eval_clean_stats": st_re,
        "canonical_train_multitask_rows": len(merged),
        "regime_holdout_eval_rows": len(reg_e_clean),
    }, indent=2))


if __name__ == "__main__":
    main()
