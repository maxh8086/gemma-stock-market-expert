# Standard Operating Procedure (`gemma-stock-market-expert`)

## 1. Holdout & Audit Guardrails (Mandatory)
- **Filing Holdouts (`150`):** Never include any `seq_id` (or `bundle_seq_ids`) from `Market-Scanner/data/research/finding27d` (`48`), `finding27e` (`50`), or `finding27f` (`50`) in any training/validation split.
- **Unseen-Company Holdout (`30` companies / `87` bundles):** `stock_regime_v1` uses a strict company-level split (`datasets/regime_holdout_eval.jsonl`), disjoint from `train.jsonl` / `validation.jsonl` tickers.
- **Audit Before Split:** Run [`scripts/clean_datasets.py`](../scripts/clean_datasets.py) and [`scripts/audit_datasets.py`](../scripts/audit_datasets.py) (re-verified in [`docs/DATASET_AUDIT_v0.2.2.md`](DATASET_AUDIT_v0.2.2.md)) before every split and HF Hub sync (`0` corrupt PNGs, `0` schema/JSON errors, `0` leakage).

## 2. Multi-Task Dataset (`5,490` Train/Val + `87` Regime Eval)
- Base model: `unsloth/gemma-4-E4B-it` (`gemma-4` chat template, `enable_thinking=False` for structured JSON extraction).
- Multimodal policy: **Vision ON (`finetune_vision_layers=True`)**, **Audio & Video OFF** (frozen in base weights; no audio/video LoRA deltas since training data is text + `7,383` rendered PDF page PNGs).
- **11-Task Mix (`4,938` train / `552` validation):** `order_v1`, `capacity_v1`, `guidance_v1`, `concall_v1`, `results_v1`, `rating_v1`, `filing_v1`, `corporate`, `conclude`, `smart_decision`, and `stock_regime_v1` — tracked in [`prompts/registry_v1.json`](../prompts/registry_v1.json) and pinned in [`configs/train_v1.yaml`](../configs/train_v1.yaml) at HF revision `55cfb528becd22259ed4be7f0385c549356b66e4`.
- Includes balanced cohorts: base filings + `44` post-2015 distress/IBC stocks (`656` rows) + `86` flagship/Top-50 post-2020 multibagger stocks (`1,726` rows).

## 3. Cloud Training (`Modal H200 bf16` Recommended, or Colab/Kaggle)
- Keep `.env` and private keys off cloud runs; pass `GEMMA_HF_TOKEN` only via Modal Secret (`gemma-hf-secret`) or Colab/Kaggle Secrets (`kaggle_secrets.UserSecretsClient`).
- **Primary Path — Modal `H200` (`141 GB` VRAM, native `bf16`):** Run [`scripts/train_modal.py`](../scripts/train_modal.py) (`bf16` LoRA `load_in_4bit=False`, batch `4 x 2 = 8`, `3` epochs, `~15–20 min`). Merges LoRA, converts to **`IQ4_XS` GGUF**, writes `run_manifest.json`, and pushes both `lora/` + GGUF straight to `maxh8086/gemma-stock-market-expert`.
- **Fallback Notebook Path — Colab / Kaggle (`scripts/train_unsloth_gemma4_e4b.ipynb`):**
  - Pin single GPU (`CUDA_VISIBLE_DEVICES=0`) to avoid multi-GPU `T4 x2` tensor splits; use `LazyVisionList` + `snapshot_download(..., revision=DATASET_REV)` for PNGs; note T4 `float32` fallback takes `~14h` for 3 epochs (`~4.8h` per epoch).

## 4. `IQ4_XS` GGUF Quantization & Local Ollama Packaging (`gemma-market-expert`)
- Target quantization & Ollama tag: **`IQ4_XS`** (`4.25 bpw`) -> **`gemma-market-expert:v1.0-iq4_xs`** (`3.09–3.2 GB` VRAM on RTX 4060 `8 GB`).
- **From Modal/Cloud Stage 10:** Pull `IQ4_XS` GGUF from `maxh8086/gemma-stock-market-expert` directly into Ollama.
- **From Local `llama.cpp` (`C:\Users\vaibh\Downloads\Projects\llama.cpp`):** Run [`scripts/package_gguf_ollama.ps1`](../scripts/package_gguf_ollama.ps1) (`-Quant IQ4_XS -ModelPrefix gemma-market-expert -OllamaModelName gemma-market-expert:v1.0-iq4_xs`, with optional `-ImatrixFile` and `-PushToHf`).
- Ollama runtime env: default context window (no `num_ctx` override), `num_gpu 99`, `temperature 0.0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=1`.

## 5. Automated Eval Gate & GitHub / Hugging Face Hub Split
- **Eval Gate:** Run [`scripts/eval_v1.py`](../scripts/eval_v1.py) (`--model gemma-market-expert:v1.0-iq4_xs`) on `87` unseen-company `stock_regime_v1` bundles (`100%` JSON validity, distress risk > multibagger risk, `<= 5.0s` warm avg) and `score_first.py` on `finding27d/e/f` vs. stock `Q4_K_M` (`41/48` `85.4%`, `40/50` `80.0%`).
- **GitHub (`maxh8086/gemma-stock-market-expert`):** Text/code/configs/docs only (`SemVer` PRs -> `main`); binaries & datasets excluded via `.gitignore`.
- **Hugging Face Dataset (`maxh8086/gemma-stock-market-expert-data`):** Versioned splits, `7,383` PNGs, and synced LLMOps docs.
- **Hugging Face Model (`maxh8086/gemma-stock-market-expert`):** `lora/`, `IQ4_XS` GGUF, `run_manifest.json`, and model card pinning exact `(code_git_sha, dataset_revision)`.

## 6. Concall Audio/Video Ingestion Plan (FFmpeg + `faster-whisper` -> Text + Key Slides)
- Keep `gemma-4-E4B-it` focused on **Text + Key Slide Images**: extract `16 kHz` WAV + scene-changed slide PNGs (`ffmpeg`), transcribe sequentially with `faster-whisper` (`~1.5–2.5 GB` VRAM, then unload), and run `concall_v1` map-reduce over `3K–6K` token chunks.

## References
- [`README.md`](../README.md) | [`docs/LLMOPS_ARCHITECTURE.md`](LLMOPS_ARCHITECTURE.md) | [`docs/LLMOPS_PLAYBOOK.md`](LLMOPS_PLAYBOOK.md) | [`docs/DATASET_AUDIT_v0.2.2.md`](DATASET_AUDIT_v0.2.2.md) | [`configs/train_v1.yaml`](../configs/train_v1.yaml) | [`prompts/registry_v1.json`](../prompts/registry_v1.json)
