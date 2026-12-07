# LLMOps Best Practices Playbook & Starter Prompt

A practical field guide capturing the **LLMOps engineering practices** applied while building `gemma-stock-market-expert`, plus a reusable **Starter Prompt** for initiating future domain-specific fine-tuning projects from scratch.

---

## Part 1: LLMOps Best Practices Covered in This Project

1. **Problem Framing & Baseline First (Before Any Fine-Tuning):**
   - Never fine-tune blindly. Benchmark the unmodified base quantized model first under real production constraints (`8 GB` VRAM `hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M`, `think=False`, default Ollama context):
     - Established baselines: **`41/48` (`85.4%`)** on `finding27d` (`4.27s` warm avg, `3.09 GB` VRAM) and **`40/50` (`80.0%`)** on `finding27e` (`4.16s` warm avg).
   - Diagnose *why* errors happen before collecting data: we discovered OCR-missing table PDFs (`RVNL` page 2) are solved by `pymupdf` image rendering (`5.24s`), guiding our decision to enable `finetune_vision_layers=True` while turning Audio/Video OFF.

2. **Separate Lifecycles (Code vs. Data vs. Weights vs. Env/Secrets):**
   - **Code & Recipes (`GitHub`):** SemVer (`VERSION`, `CHANGELOG.md`), PR-only workflow into `main`.
   - **Datasets & Images (`HF Dataset Hub`):** Large JSONLs (`5,490` rows) & PNGs (`7,383` files) live in Hugging Face (`maxh8086/gemma-stock-market-expert-data`), pinned in [`configs/train_v1.yaml`](../configs/train_v1.yaml) by **immutable commit SHA**, never mutable branch names.
   - **Secrets & Runtime Configs:** API keys/tokens stay in User env / `.env` (never Git or cloud notebooks); hardware tuning (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) is scripted explicitly.

3. **Strict Leakage Prevention & Company-Level Holdouts:**
   - **Filing Holdout Isolation:** `150` benchmark filings (`finding27d/e/f`) are excluded at ingestion (`_load_holdout_ids`) and checked even inside multi-filing bundle IDs (`bundle_seq_ids`).
   - **Company-Level Split (`stock_regime_v1`):** Evaluating on random filings from the same company tests *memorization*, not generalization. Holding out `30` completely unseen companies in `datasets/regime_holdout_eval.jsonl` (`87` bundles) proves generalization to unfamiliar tickers.

4. **As-Of Evidence Grounding (No Lookahead Bias):**
   - Teacher models (`nvidia/nemotron-3-ultra-550b-a55b:free`) classify **only** from as-of filings, credit ratings, promoter pledge, and quarterly results — never seeing post-hoc stock return labels. Cross-cohort examples (e.g., `GENSOL` pre-crisis growth vs. post-crisis distress, `JAYNECOIND` `99.87%` pledge risk) stay truthful.

5. **Pre-Training Data Audit Before Cleaning ("Document Before Mutating"):**
   - Always run a read-only audit (`audit_datasets.py`) and record every anomaly in [`docs/DATASET_AUDIT_v0.2.2.md`](DATASET_AUDIT_v0.2.2.md) *before* touching data.
   - Deterministic cleanup (`clean_datasets.py`) caught and fixed:
     - `1` corrupt `0`-byte PNG (`105931743_p2.png` — would have crashed `PIL.Image.open()` mid-epoch),
     - `3` schema enum drifts (`concall_v1` `"bullish"` -> `"positive"`),
     - `22` PDF mojibake (`\ufffd`) strings, and
     - `47` missing `symbol` metadata rows.

6. **Knowledge Distillation & Cost-/Quota-Aware Teacher Pipelines:**
   - **Head-to-Head Teacher Benchmark First:** Before labeling thousands of rows, run a calibration comparison across candidate teachers (e.g., `gemini-3.5-flash-lite` vs. `nvidia/nemotron-3-ultra-550b-a55b:free` on overlapping rows) and verify schema compliance + deterministic agreement.
   - **Strict Teacher Rules:** Enforce schema-constrained JSON output, set `"reasoning": {"enabled": False}` on reasoning teachers so `<think>` tokens don't exhaust `max_tokens` returning `None`, batch `5–10` filings/call with automatic single-row fallback on parse errors, save resumable JSONL/CSV checkpoints per batch, and never leak ground-truth outcome tags into teacher prompts.

7. **Single-Source Prompt/Schema Versioning & Deterministic Guardrails:**
   - Versioned contracts (`prompts/registry_v1.json`) prevent train/serve skew (`_v1` -> `_v2` on breaking changes).
   - Keep deterministic code guardrails around LLM outputs (`_ground_order_value` / `_reconcile_order_value` for MW/GW vs. INR Cr) rather than expecting weights alone to replace validation.

8. **Automated Eval Gate, Immutable Tags & Instant Rollback:**
   - Every candidate `Q4_K_M` GGUF must pass `scripts/eval_v1.py` (`100%` valid JSON, distress/multibagger separation, `<= 5.0s` warm latency, and `finding27` >= baseline) before deployment.
   - Tag Ollama releases immutably (`gemma-stock-expert:v1.0-q4_k_m`) so `Market-Scanner`'s `llm_provider_configs` can promote or roll back in one click.

---

## Part 2: Reusable Starter Prompt for Future LLMOps Projects

Copy and customize the bracketed fields below when starting any new domain-specific fine-tuning & LLMOps project:

```text
You are an expert LLMOps & Applied ML Engineer. I want to build, fine-tune, evaluate, and deploy a domain-specific local LLM system from scratch following production LLMOps best practices.

### Project Goal & Constraints
- Domain & Use Cases: [e.g., Indian equity exchange filings: extraction, summarization, classification]
- Base Model & Target Runtime: [e.g., unsloth/gemma-4-E4B-it -> Q4_K_M GGUF via Ollama on 8 GB VRAM]
- Modalities Needed: [e.g., Text + PDF page Vision ON; Audio/Video OFF]
- Latency & Accuracy Targets: [e.g., <= 5s warm avg, >= 95% structured JSON accuracy, 0 schema errors]
- Inference App Integration: [e.g., Market-Scanner / REST / MCP]

### Required LLMOps Workflow (Execute in Order, No Shortcuts)
1. **Baseline First:** Benchmark the unmodified base quantized model on a frozen holdout set under exact prod constraints (VRAM, context size, temperature=0). Diagnose failure modes before collecting training data.
2. **Repo & Separate Lifecycles:** Set up a dedicated Git repo (`VERSION`, `CHANGELOG.md`, PR workflow) separate from the dataset/model registry on Hugging Face Hub (`hf_sync.py`, keeping binaries/secrets out of Git).
3. **Versioned Task & Schema Registry:** Define strict versioned schemas (`<task>_v1`) in a single registry so training and inference share identical contracts.
4. **Leakage-Free Dataset, Holdout Splits & Teacher Distillation:**
   - Exclude all eval holdouts at ingestion; enforce entity/company-level splits for classification tasks; include domain-balanced cohorts (e.g., edge/distress cases alongside top performers).
   - For LLM knowledge distillation, benchmark candidate teachers on a small overlap slice first, enforce strict JSON schemas matching inference, disable hidden reasoning tokens (`reasoning: {enabled: false}`) where they truncate JSON, use resumable per-batch checkpoints with single-item fallback + daily quota tracking, and never leak ground-truth labels into teacher prompts.
5. **Audit Before Clean, Clean Before Split:** Run a read-only audit first (JSON validity, schema enums, image `PIL.Image.verify()`, text mojibake, leakage checks), document all anomalies before fixing, clean deterministically, then create stratified `train` / `validation` splits and pin the immutable HF commit SHA.
6. **Declarative Config & Resumable, Guardrailed Training:**
   - Write `configs/train_v1.yaml` pinning `(code_sha, dataset_hf_sha, seed, LoRA rank, modalities, eval_gates)`.
   - Use **resumable checkpoints** (`save_strategy="steps"`/`"epoch"`, `save_total_limit=3`, automatic `resume_from_checkpoint` detection, and persistent output dir e.g. Google Drive/HF Hub backup so Colab/Kaggle disconnects lose minutes, not hours).
   - Enable only required modalities (e.g., Vision ON, Audio/Video OFF), cap epochs (`3–5` max for structured JSON with `load_best_model_at_end=True` and `EarlyStoppingCallback`), verify exact `processor` vs `tokenizer` APIs, keep `<think>`/chat templates identical between training and inference, and run a 1-row post-train JSON sanity check before uploading the LoRA adapter + `run_manifest.json`.
   - Package a reproducible Colab/Kaggle `.ipynb` notebook organized into clear numbered sections/stages, each with descriptive Markdown explanations and inline code comments (verified for valid notebook JSON and cell syntax).
7. **Automated Eval Gate & Immutable Serving Tags:** Build `eval_v1.py` to gate promotion on accuracy, schema validity, calibration, and latency before tagging (`<model>:v1.0-q4_k_m`) and wiring into the production router with fallback + rollback support.

Start by asking any clarifying questions about my data sources, hardware, and holdout benchmarks, then propose Phase 1 (Baseline + Repo Scaffolding).
```
