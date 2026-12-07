# gemma-stock-market-expert

Dedicated dataset, training, quantization, and evaluation repository for fine-tuning **`gemma-4-E4B-it`** into a multi-task Indian equity & exchange-filing analyst, deployed locally on Ollama (`Q4_K_M` / `IQ4_XS`) for **Market-Scanner**.

## Structure

- `datasets/` — Audited `5,490`-row multi-task train/val split (`11` tasks including `stock_regime_v1`) + `87` unseen-company `regime_holdout_eval.jsonl` rows, strictly disjoint from `finding27d` (`48`), `finding27e` (`50`), and `finding27f` (`50`) holdouts.
- `configs/` & `prompts/` — Declarative LLMOps training config ([`configs/train_v1.yaml`](configs/train_v1.yaml)) and versioned task/schema registry ([`prompts/registry_v1.json`](prompts/registry_v1.json)).
- `scripts/` — Dataset builders, cleanup & audit gates ([`scripts/audit_datasets.py`](scripts/audit_datasets.py)), automated Ollama eval gate ([`scripts/eval_v1.py`](scripts/eval_v1.py)), Colab/Kaggle Unsloth QLoRA training notebook/script, local `llama.cpp` merge/quantize scripts, and HF Hub sync helpers.
- `modelfiles/` — Ollama `Modelfile` templates (default Ollama context window, `num_gpu 99`, `temperature 0.0`).
- `evals/` — Apple-to-apple benchmark scripts and JSON receipts vs. stock `hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M` (`41/48` on `finding27d`, `40/50` on `finding27e`).
- [`docs/LLMOPS_ARCHITECTURE.md`](docs/LLMOPS_ARCHITECTURE.md) — End-to-end LLMOps lineage, versioning, eval gate, and rollback architecture.
- [`docs/LLMOPS_PLAYBOOK.md`](docs/LLMOPS_PLAYBOOK.md) — Field guide of LLMOps best practices applied in this project + reusable starter prompt for future projects.
- [`docs/DATASET_AUDIT_v0.2.2.md`](docs/DATASET_AUDIT_v0.2.2.md) — Pre-training dataset audit log, fixes applied, and leakage verification.
- [`docs/SOP.md`](docs/SOP.md) — End-to-end Standard Operating Procedure from dataset curation to Ollama deployment and HF Hub sync.
- [`docs/MODEL_SPEC.md`](docs/MODEL_SPEC.md) — Consolidated multi-task architecture, schemas, hardware targets, and holdout rules.

## References

- **GitHub (Code & Docs):** https://github.com/maxh8086/gemma-stock-market-expert
- **Scripts & Templates:** [`scripts/build_dataset.py`](scripts/build_dataset.py) | [`scripts/train_unsloth_gemma4_e4b.py`](scripts/train_unsloth_gemma4_e4b.py) | [`scripts/package_gguf_ollama.ps1`](scripts/package_gguf_ollama.ps1) | [`scripts/hf_sync.py`](scripts/hf_sync.py) | [`modelfiles/Modelfile.template`](modelfiles/Modelfile.template)
- **Hugging Face Hub (Public):** [`maxh8086/gemma-stock-market-expert-data`](https://huggingface.co/datasets/maxh8086/gemma-stock-market-expert-data) (datasets) & [`maxh8086/gemma-stock-market-expert`](https://huggingface.co/maxh8086/gemma-stock-market-expert) (LoRA + GGUFs)
- **Upstream Baseline & Eval Report:** `Market-Scanner/docs/progress/finding27-fix-regression.md` (stock `Q4_K_M`: `41/48` on `finding27d`, `40/50` on `finding27e`)
