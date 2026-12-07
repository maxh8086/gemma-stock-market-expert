# LLMOps Architecture & Lifecycle (`gemma-stock-market-expert`)

This repository follows production **LLMOps** engineering practices so every model release is **reproducible, auditable, leakage-free, and safely reversible** across local (`Ollama` / `8 GB VRAM`) and cloud (`Hugging Face Hub` / `Colab` / `Kaggle`) environments.

---

## 1. End-to-End Lineage Contract

Every promoted model carries a verifiable lineage tuple recorded in its Model Card and `evals/eval_<tag>.json` receipt:

```text
Code (GitHub SemVer + Git SHA)
  + Dataset (HF Hub Immutable Commit SHA + Audit Report)
  + Prompt & Schema Registry (prompts/registry_v1.json)
  + Training Config (configs/train_v1.yaml -> Modal H200 train_modal.py or Colab/Kaggle .ipynb)
  -> Adapter + Merged bf16 + IQ4_XS GGUF (HF Model Hub)
  -> Automated Eval Gate (finding27d/e/f + unseen-company regime holdouts)
  -> Immutable Ollama Tag (e.g. gemma-market-expert:v1.0-iq4_xs)
```

---

## 2. Versioning Strategy Across Layers

| Layer | Artifact | Versioning Mechanism | Rule |
|---|---|---|---|
| **Code & Pipelines** | `scripts/`, `docs/`, `configs/` | Git SemVer (`VERSION`, `CHANGELOG.md`, PRs -> `main`) | No direct commits on `main`; PR + tag per milestone. |
| **Datasets & Images** | `train.jsonl`, `validation.jsonl`, `regime_holdout_eval.jsonl`, `images/` | **Immutable HF Hub SHA** (`maxh8086/gemma-stock-market-expert-data`) | `configs/train_v1.yaml` always pins an exact HF commit SHA, never a mutable branch name. |
| **Prompts & Schemas** | `prompts/registry_v1.json` | Explicit schema suffix (`order_v1`, `stock_regime_v1`) | Breaking field/instruction changes bump `_v1` -> `_v2` rather than mutating in place. |
| **Model Weights & GGUFs** | `bf16` LoRA (`~65 MB`), `IQ4_XS` GGUF | HF Model Hub + **immutable Ollama tags** | Never overwrite `:latest` blindly; deploy explicit `:v1.0-iq4_xs` tags for instant rollback. |
| **Env Vars & Secrets** | `.env`, User env, Docker Compose | Git `env.template` (keys only); secrets out of Git/clouds | Hardware flags (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) live in startup scripts/Compose. |

---

## 3. Data Quality, Holdout Isolation & Leakage Prevention

1. **Zero Holdout Leakage:**
   - All `150` `finding27d` (`48`), `finding27e` (`50`), and `finding27f` (`50`) filings are excluded at ingestion (`_load_holdout_ids`) and re-verified post-split (`audit_datasets.py`).
   - `stock_regime_v1` uses a **company-level split**: `30` evaluation companies (`8` distress, `14` multibagger, `8` neutral) live exclusively in `datasets/regime_holdout_eval.jsonl` (`87` bundles) and never appear in `train.jsonl` / `validation.jsonl` (`stock_regime_v1` train split).
2. **Pre-Training Integrity Gate (`scripts/clean_datasets.py` + `scripts/audit_datasets.py`):**
   - Verifies every rendered PNG via `PIL.Image.verify()`.
   - Normalizes schema enum drifts, strips PDF mojibake (`\ufffd`), and validates 100% JSON parseability across all `5,490` train/val + `87` eval rows.

---

## 4. Automated Evaluation Gate & Promotion

Before promoting any fine-tuned `IQ4_XS` GGUF into `Market-Scanner`:
1. Run `scripts/eval_v1.py --model gemma-market-expert:v1.0-iq4_xs` against:
   - Unseen-company `datasets/regime_holdout_eval.jsonl` (schema validity, Macro-F1, Distress-vs-Multibagger separation, confidence calibration, warm latency).
   - `Market-Scanner` `finding27d`/`e`/`f` baselines (`85.4%` / `80.0%` stock `Q4_K_M`).
2. Only promote when all `eval_gates` in `configs/train_v1.yaml` pass (`0` JSON parse errors, `<= 5.0s` warm avg, accuracy >= baseline).

---

## 5. Production Observability & `v2` Iteration Loop

- **Serving & Rollback (`Market-Scanner`):** `llm_router.py` + `llm_provider_configs` DB table allow zero-downtime switching or rollback between Ollama model tags and cloud fallbacks (OpenRouter / Gemini).
- **Telemetry:** Production calls log latency, schema parse errors, and grounding overrides in PostgreSQL (`llm_calls` / `llm_usage_logs`).
- **v2 Roadmap (Data-Centric):** Capture production edge cases and evaluate after `v1` whether to add a `tool_calling_v1` slice (replay-mixed with `v1` data to avoid catastrophic forgetting).
