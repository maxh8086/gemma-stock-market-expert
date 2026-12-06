# Consolidated Multi-Task Fine-Tuning Spec (`gemma-4-E4B-it`)

1. **Runtime & Hardware:**
   - Target local model: `hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M` (`3.09 GB` VRAM at `num_ctx=16384`, `4611 / 8188 MiB` GPU on RTX 4060 Laptop GPU, `4.27s` warm avg).
   - Training host: Free `16 GB+` cloud GPU (**Kaggle** `2x T4`/`P100`, **Google Colab** `T4` with `fp16=True`, or **Modal/Lightning** `L4`/`A10G` with `bf16=True`). Download only the `~65 MB` `r=16` LoRA adapter; keep `.env`/secrets off cloud notebooks (public NSE/BSE filings only).
   - Local merge & quantization tools (already on disk under `C:\Users\vaibh\Downloads\Projects\llama.cpp`): `convert_hf_to_gguf.py`, `convert_lora_to_gguf.py`, `llama-b11712-bin-win-cuda-12.4-x64\llama-quantize.exe`, and `llama-imatrix.exe`.
   - Multimodal strategy: **Vision ON (`finetune_vision_layers=True`)**, **Audio & Video OFF** (unused/disabled). Feed **rendered PDF page images + `pypdf` text** on table-heavy/scanned filings (`RVNL`, financial statements, credit ratings, capacity tables) alongside `finetune_language_layers=True`.

2. **Multi-Task Dataset Scope (single LoRA, schema-routed by `kind`):**
   - **Existing `scanner/llm.py` & `scanner/conclude.py` tasks:**
     - `order_v1` (`KIND_ORDER`): buyer-role (`other`) disambiguation, MW/capacity-only (`null`), split-order sums (`JWL`), long-term PSA durations (`ADANIPOWER`).
     - `capacity_v1` (`KIND_CAPACITY`): `existing_capacity`, `proposed_capacity`, `capacity_unit`, `capacity_multiple`, `capex_amount`/`capex_unit`, `commissioning_target`, `is_planned` (text + PDF table images).
     - `guidance_v1` (`KIND_GUIDANCE`): `candidates[]` (`action`, `period`, `quote`, `attribution`, `condition`, `baseline_quote`, `adopted_quote`) across `3K–6K` token chunks.
     - `conclude` (`scanner/conclude.py`): 3-sentence grounded synthesis over insight packets (`price`, `fundamentals`, `orders`, `corporate`, `forecast`) citing real `evidence` keys with zero unverified numbers.
   - **Missing `enrich` & `tiered_llm.py` use cases:**
     - `corporate` bonus & demerger extraction (`scanner/conclude.py`, `scanner/factors.py`): demerger ratio, resulting entity, record/effective date, and bonus ratio from free-text filings.
     - `smart_decision` accounting/governance red-flag & anomaly audit (`scanner/tiered_llm.py`): audit `pledged_pct`, `debt_to_equity`, `qoq_growth_pct` vs. `yoy_growth_pct`, `rev_ttm_dev_pct`, `pe_vs_industry_pct`, and auditor/related-party notes.
   - **New document-intelligence use cases:**
     - `concall_v1`: `3K–6K` token map-reduce concall summary (demand outlook, margin/capex commentary, Q&A risks, management tone).
     - `results_v1`: Annual & quarterly report table conversion (P&L, balance sheet, segment tables from text + PDF page images), `statement_type` (`audited` vs. `unaudited`/`limited review`, standalone vs. consolidated), `period_label`, and auditor qualifications / emphasis of matter.
     - `rating_v1`: Credit rating reports (agency, instrument/debt quantum, rating + outlook, key drivers/sensitivities).
     - `filing_v1`: Other exchange filings (QIP/fundraising, litigation/regulatory orders, KMP changes, promoter pledges).

3. **Holdout & Eval:**
   - Zero overlap with `finding27d` (`48` filings) and `finding27e` (`50` filings); target **`250–300` samples per task type** (`2,500–3,000` total across all `10` tasks) with original file/source references (`source_ref`) recorded in `datasets/dataset_review.csv`, benchmarked apple-to-apple via `score_first.py` against the `41/48` (`85.4%`) / `40/50` (`80.0%`) stock `Q4_K_M` baseline.

## References
- Repository overview: [`README.md`](../README.md) (https://github.com/maxh8086/gemma-stock-market-expert)
- Execution & HF sync SOP: [`docs/SOP.md`](SOP.md)
- Dataset & trainer scripts: [`scripts/build_dataset.py`](../scripts/build_dataset.py), [`scripts/train_unsloth_gemma4_e4b.py`](../scripts/train_unsloth_gemma4_e4b.py), [`scripts/hf_sync.py`](../scripts/hf_sync.py)
- Upstream Market-Scanner regression log: `Market-Scanner/docs/progress/finding27-fix-regression.md`
