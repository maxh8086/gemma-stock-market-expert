# Dataset Pre-Training Audit (`v0.2.2`)

**Date:** 2026-12-07  
**Auditor:** Hydrogen (`gemini-4-hydrogen`)  
**Scope:** Full integrity, schema, image, leakage, and semantic-quality review across `train_multitask_nemotron_v2.jsonl`, `regime_train.jsonl`, `regime_holdout_eval.jsonl`, and `datasets/images/` **prior to applying fixes or starting QLoRA training**.

---

## 1. Observations Recorded Before Changes

1. **Corrupt / Empty Rendered Image (1 / 7,383 PNGs):**
   - `datasets/images/105931743_p2.png` (`guidance_v1`, `seq_id=105931743`) is `0` bytes (`105931743_p1.png` is `219,922` bytes; source PDF `105931743.pdf` has `39` pages).
   - **Impact:** Would raise `UnidentifiedImageError` inside `UnslothVisionDataCollator` / `PIL.Image.open()` mid-epoch if unfixed.
   - **Planned Fix:** Re-render page 2 of `105931743.pdf` (or remove `images/105931743_p2.png` from disk & `image_paths` if unreadable) and verify all PNGs via `PIL.Image.verify()`.

2. **Minor Enum Drift in `concall_v1` (`3` rows):**
   - `seq_id=106879793` (`TERASOFT`), `106877058` (`ADROITIND`), `106875415` (`TEMBO`) emitted `management_tone: "bullish"` instead of `"positive"` (bleed-over from `guidance_v1` enum).
   - **Planned Fix:** Normalize `management_tone: "bullish"` -> `"positive"` in `concall_v1`.

3. **Unicode Replacement Characters (`\ufffd`) in Extracted PDF Text (`22` rows total):**
   - `20` rows in `train_multitask_nemotron_v2.jsonl` (e.g., `106846700` `UNOMINDA`, `106780109` `HFCL`, `106866267` `AVANTIFEED`, `106863134` `IFGLEXPOR`, `106879255` `ICRA`) and `2` rows in `regime_train.jsonl` (`regime_JPINFRATEC_w0`, `regime_MEP_w0`) contain `\ufffd` PDF mojibake characters.
   - **Planned Fix:** Strip `\ufffd` (and collapse extra whitespace) cleanly from prompts and JSON string values.

4. **Missing `symbol` Metadata on `48` Ground-Truth Rows (`finding27`):**
   - `48` `order_v1` rows imported from `finding27` have `symbol: ""` in metadata (no effect on `messages`, since prompts contain the filing text).
   - **Planned Fix:** Backfill `symbol` from PostgreSQL `announcements` by `seq_id` where available.

5. **Manifest Index Counters (`manifest_nemotron_v2.json`):**
   - Earlier `_flush_outputs()` in `label_dataset.py` did not recompute `total_indexed_rows` and `tasks_indexed` when new slice rows (`+656` distress, `+1,715` multibagger) were merged.
   - **Fix Applied in `label_dataset.py`:** Recompute both directly from `review_rows`.

6. **Clean Checks (Zero Anomalies Found):**
   - **Leakage:** `0` overlap with `150` `finding27d`/`e`/`f` holdouts (including `bundle_seq_ids` inside `stock_regime_v1`); `0` symbol overlap between `regime_train.jsonl` and the `30` unseen companies in `regime_holdout_eval.jsonl`.
   - **JSON / Schema Validity:** `0` invalid/non-dict JSON outputs across all `4,830+` reviewed `train_multitask_nemotron_v2.jsonl` rows and all `480` `stock_regime_v1` rows; `100%` consistent schema keys per task.
   - **HTML / Error Junk:** `0` HTTP 404/CAPTCHA/Access Denied/boilerplate prompts.
   - **`order_v1` Magnitude / Unit Sanity:** `0` `>100,000 Cr` absurd values and `0` MW/GW confused into `inr_amount`.
   - **`stock_regime_v1` Cohort Separation (`480` rows, `bad_schema: 0`):**
     - Train (`393`): Distress `mean_risk=73.7` / `mean_catalyst=17.8` vs. Multibagger `mean_risk=32.0` / `mean_catalyst=54.7` vs. Neutral `mean_risk=22.5` / `mean_catalyst=33.2`.
     - Unseen 30-company Holdout Eval (`87`): Distress `mean_risk=61.0` / `31.2` vs. Multibagger `28.8` / `53.2` vs. Neutral `25.4` / `34.2`.
     - Cross-cohort predictions (`GENSOL` pre-crisis `w0`, `SUZLON` post-IBC turnaround, `JAYNECOIND` `99.87%` pledge risk, `WEBELSOLAR` `89.39%` pledge risk) reflect genuine as-of evidence rather than label noise.

---

## 2. Post-Fix Verification (100% Clean)

Executed `scripts/clean_datasets.py`, `scripts/split_dataset.py`, and `scripts/audit_datasets.py`:

- **Fixes Applied:**
  - `105931743_p2.png` (`0` bytes): re-rendered cleanly from `105931743.pdf` page 2 and verified via `PIL.Image.verify()` (`dropped_png_refs: 0`).
  - `concall_v1` enum drift: `3` rows normalized from `"bullish"` -> `"positive"`.
  - PDF mojibake (`\ufffd`): `22` rows stripped (`20` in main/slices, `2` in `regime_train.jsonl`, `0` in `regime_holdout_eval.jsonl`).
  - Ground-truth `symbol` metadata: `47` of `48` `finding27` rows backfilled from PostgreSQL.
- **Final Counts (`5,490` train/val + `87` unseen-company regime holdout + `150` `finding27d/e/f` holdouts):**
  - `datasets/train.jsonl`: **`4,938`** rows (stratified across 11 tasks x image presence)
  - `datasets/validation.jsonl`: **`552`** rows
  - `datasets/regime_holdout_eval.jsonl`: **`87`** rows across `30` unseen companies
- **Final Integrity & Leakage Checks:**
  - `train_val_seq_overlap`: **`0`**
  - `finding27_holdout_overlap`: **`0`**
  - `bundle_finding27_overlap`: **`0`**
  - `regime_eval_symbol_overlap_with_regime_train`: **`0`**
  - `missing_or_empty_images`: **`0`**
  - `invalid_or_non_dict_json_answers`: **`0`**
  - `prompt_chars` `(p50, p95, max)`: `(542, 8265, 15139)`
  - `answer_chars` `(p50, p95, max)`: `(234, 1325, 2938)`
