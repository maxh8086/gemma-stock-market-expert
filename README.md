# gemma-stock-market-expert

Dedicated dataset, training, quantization, and evaluation repository for fine-tuning **`gemma-4-E4B-it`** into a multi-task Indian equity & exchange-filing analyst, deployed locally on Ollama (`Q4_K_M` / `IQ4_XS`) for **Market-Scanner**.

## Structure

- `datasets/` — Curated multi-task training & validation JSONL files (`order_v1`, `capacity_v1`, `guidance_v1`, `conclude`, `corporate`, `smart_decision`, `concall_v1`, `results_v1`, `rating_v1`, `filing_v1`), strictly disjoint from `finding27d` (`48`) and `finding27e` (`50`) holdouts.
- `scripts/` — Dataset builders, holdout-overlap checkers, Colab/Kaggle Unsloth QLoRA training notebook/script, local `llama.cpp` merge/quantize scripts, and Hugging Face Hub sync helpers.
- `modelfiles/` — Ollama `Modelfile` templates (default Ollama context window, `num_gpu 99`, `temperature 0.0`).
- `evals/` — Apple-to-apple benchmark scripts and scorecards vs. stock `hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M` (`41/48` on `finding27d`, `40/50` on `finding27e`).
- [`docs/SOP.md`](docs/SOP.md) — End-to-end Standard Operating Procedure from dataset curation to Ollama deployment and HF Hub sync.
- [`docs/MODEL_SPEC.md`](docs/MODEL_SPEC.md) — Consolidated multi-task architecture, schemas, hardware targets, and holdout rules.

## References

- **GitHub (Code & Docs):** https://github.com/maxh8086/gemma-stock-market-expert
- **Scripts & Templates:** [`scripts/build_dataset.py`](scripts/build_dataset.py) | [`scripts/train_unsloth_gemma4_e4b.py`](scripts/train_unsloth_gemma4_e4b.py) | [`scripts/package_gguf_ollama.ps1`](scripts/package_gguf_ollama.ps1) | [`scripts/hf_sync.py`](scripts/hf_sync.py) | [`modelfiles/Modelfile.template`](modelfiles/Modelfile.template)
- **Hugging Face Hub (Public):** [`maxh8086/gemma-stock-market-expert-data`](https://huggingface.co/datasets/maxh8086/gemma-stock-market-expert-data) (datasets) & [`maxh8086/gemma-stock-market-expert`](https://huggingface.co/maxh8086/gemma-stock-market-expert) (LoRA + GGUFs)
- **Upstream Baseline & Eval Report:** `Market-Scanner/docs/progress/finding27-fix-regression.md` (stock `Q4_K_M`: `41/48` on `finding27d`, `40/50` on `finding27e`)
