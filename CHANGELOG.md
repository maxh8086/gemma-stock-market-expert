# Changelog

All notable changes to `gemma-stock-market-expert` are documented in this file.
Versioning follows `MAJOR.MINOR.PATCH` tracked in [`VERSION`](VERSION).

## Unreleased

## [0.3.21] - 2026-12-08
### Changed
- Renamed model prefix & Ollama tag across `configs/train_v1.yaml`, `scripts/package_gguf_ollama.ps1`, and `scripts/train_modal.py` to `gemma-4-e4b-it-market-expert` (`gemma-4-e4b-it-market-expert:v1.0-iq4_xs`) so the base model & version prefix remain explicit.

## [0.3.20] - 2026-12-08
### Fixed
- `scripts/train_modal.py` & `scripts/train_unsloth_gemma4_e4b.ipynb`: Passed `imatrix_file=True` to `save_pretrained_gguf(..., quantization_method="iq4_xs")` as required by Unsloth for IQ low-bit quants.
- `scripts/train_modal.py`: Added `export_cached_lora_gguf` (`--export-only` on `A10G` `\$0.99/hr`) to convert already-trained `/cache/outputs/gemma-market-expert-v1/lora` to `IQ4_XS` GGUF and push to `maxh8086/gemma-stock-market-expert` without re-training.

## [0.3.19] - 2026-12-08
### Added
- `scripts/inspect_lora_weights.py` & `docs/assets/lora_weight_analysis.png`: Exact QR-SVD LoRA weight heatmap, Vision vs. Language `||ΔW||_F`, `r=16` entropy rank utilization, and `NaN`/`Inf` diagnostics.
- `docs/LLMOPS_ARCHITECTURE.md`: Documented MLflow vs. TensorBoard role, Netron `.gguf` use case, and real `H200` `checkpoint-1236` weight/rank analysis.

## [0.3.18] - 2026-12-08
### Added
- `requirements.txt` & `scripts/setup_venv.ps1`: Integrated local LLMOps + visualization dependencies (`modal`, `huggingface_hub`, `tensorboard`, `mlflow`, `netron`, `safetensors`).
- `scripts/export_telemetry_ui.py`: Exports Hugging Face `trainer_state.json` and LoRA safetensor norms into TensorBoard (`logs/tb/`) and MLflow (`mlflow.db`).
- `docs/LLMOPS_ARCHITECTURE.md` Section 7 & `docs/assets/`: Documented TensorBoard, MLflow, and Netron local UIs with verified `checkpoint-1236` reference screenshots.

## [0.3.17] - 2026-12-08
### Fixed
- `scripts/train_modal.py`: Explicitly set `HF_HUB_ENABLE_HF_TRANSFER=0` alongside `HF_XET_HIGH_PERFORMANCE=1` to eliminate the deprecated `hf_transfer` FutureWarning.

## [0.3.16] - 2026-12-07
### Changed
- Switched `configs/train_v1.yaml`, `scripts/train_modal.py`, and `scripts/train_unsloth_gemma4_e4b.ipynb` to mid-epoch step checkpointing (`save_strategy: steps`, `save_steps: 150`, `eval_steps: 150`, `warmup_steps: 50`) so checkpoints save every ~6 min.
- Increased Modal `H200` timeout to `3h` (`60 * 180`) and added `VolumeCommitCallback` (`cache_vol.commit()` in `on_save`) so checkpoints persist immediately without affecting any active Modal container.

## [0.3.15] - 2026-12-07
### Changed
- `docs/LLMOPS_ARCHITECTURE.md`: Added `How Companies Use It` column to the `Modal` vs. `AWS` vs. `Azure` comparison table.

## [0.3.14] - 2026-12-07
### Added
- `docs/LLMOPS_ARCHITECTURE.md`: Added Section 6 documenting the `Modal` vs. `AWS` vs. `Azure` enterprise platform & GPU cost comparison.

## [0.3.13] - 2026-12-07
### Fixed
- `scripts/train_modal.py`: Replaced `warmup_ratio` (removed in `transformers 5.17`) with `warmup_steps=50` and mounted a persistent `modal.Volume` (`gemma-market-cache`) for dataset PNGs, HF weights, and epoch checkpoints so restarts don't re-download 7,386 files.

## [0.3.12] - 2026-12-07
### Fixed
- `scripts/train_modal.py`: Moved `from unsloth import FastVisionModel` ahead of `transformers` and `trl` imports so all Unsloth kernel optimizations activate cleanly without warnings.

## [0.3.11] - 2026-12-07
### Changed
- Updated `docs/SOP.md` and `docs/LLMOPS_ARCHITECTURE.md` to reflect all current pipeline decisions: `5,490`-row `11`-task dataset (`55cfb528becd`), `30`-company unseen holdout (`regime_holdout_eval.jsonl`), `clean_datasets.py`/`audit_datasets.py` gate, Modal `H200` `bf16` LoRA (`train_modal.py`), `IQ4_XS` GGUF packaging (`gemma-market-expert:v1.0-iq4_xs`), and `eval_v1.py`.

## [0.3.10] - 2026-12-07
### Fixed
- `scripts/train_unsloth_gemma4_e4b.ipynb`: Added `try/except` `kaggle_secrets.UserSecretsClient` support (with env & Colab fallbacks) and `CUDA_VISIBLE_DEVICES=0` default in Stage 2 to prevent multi-GPU `cuda:0` vs `cuda:1` tensor split errors on Kaggle `T4 x2`.

## [0.3.9] - 2026-12-07
### Added
- `scripts/train_unsloth_gemma4_e4b.ipynb`: Added Stage 10 (cloud disk cleanup + in-notebook `IQ4_XS` GGUF export & HF Hub upload to `maxh8086/gemma-stock-market-expert`) and updated Stage 11 local eval gate instructions.

## [0.3.8] - 2026-12-07
### Added & Fixed
- Configured `gemma-market-expert:v1.0-iq4_xs` (`IQ4_XS` GGUF) in `configs/train_v1.yaml` and `scripts/package_gguf_ollama.ps1` (with `-ImatrixFile` and `-PushToHf` upload support).
- Added `scripts/train_modal.py` for full `bf16` LoRA training on Modal `H200` (`141 GB` VRAM) + automatic `IQ4_XS` GGUF conversion and upload to `maxh8086/gemma-stock-market-expert`.
- Fixed Stage 6 in `scripts/train_unsloth_gemma4_e4b.ipynb` with `LazyVisionList(list)` so `UnslothSFTTrainer` type-checks cleanly without eager System RAM OOM.

## [0.3.7] - 2026-12-07
### Fixed
- `scripts/train_unsloth_gemma4_e4b.ipynb`: Replaced eager list comprehension in Stage 6 with `LazyVisionDataset` + `thumbnail((1024, 1024))` so all `7,383` PNGs are loaded per-batch on demand instead of allocating `40+ GB` of System RAM at once.

## [0.3.6] - 2026-12-07
### Fixed
- `scripts/train_unsloth_gemma4_e4b.ipynb`: Replaced `load_dataset("json")` in Stage 3 with direct JSONL loading so optional `stock_regime_v1` metadata keys (`cohort`, `bundle_seq_ids`) never trigger Arrow `CastError`.

## [0.3.5] - 2026-12-07
### Changed
- Added explicit Knowledge Distillation & Teacher Pipeline best practices (teacher head-to-head calibration, schema enforcement, reasoning-token control, resumable batching, and no-outcome-leakage rules) to both Part 1 and Step 4 of the Starter Prompt in `docs/LLMOPS_PLAYBOOK.md`.

## [0.3.4] - 2026-12-07
### Changed
- Added explicit requirement for sectioned, well-documented Colab/Kaggle `.ipynb` training notebooks to Step 6 of the Reusable Starter Prompt in `docs/LLMOPS_PLAYBOOK.md`.

## [0.3.3] - 2026-12-07
### Changed
- Expanded Step 6 of the Reusable Starter Prompt in `docs/LLMOPS_PLAYBOOK.md` with explicit resumable checkpointing, persistent storage backup, `3–5` epoch overfitting guardrails, modality/template parity, and post-train sanity checks.

## [0.3.2] - 2026-12-07
### Fixed
- `scripts/train_unsloth_gemma4_e4b.ipynb`: Fixed `tokenizer` -> `processor` `NameError` in Stage 9 save/push, added `snapshot_download(..., revision=DATASET_REV)` so all `7,383` PDF page PNGs are downloaded in cloud notebooks, wired `configs/train_v1.yaml` parameters directly into training, and added Stage 8 inference sanity check + `run_manifest.json` lineage upload.

## [0.3.1] - 2026-12-07
### Added
- `docs/LLMOPS_PLAYBOOK.md`: Comprehensive summary of LLMOps best practices applied in this project plus a reusable Starter Prompt for future domain-specific LLM projects.

## [0.3.0] - 2026-12-07
### Added
- LLMOps architecture & lifecycle documentation (`docs/LLMOPS_ARCHITECTURE.md`).
- Declarative QLoRA training & eval-gate config (`configs/train_v1.yaml`) pinning dataset revision `55cfb528becd22259ed4be7f0385c549356b66e4`.
- Single-source-of-truth task & schema registry (`prompts/registry_v1.json`).
- Automated Ollama evaluation gate script (`scripts/eval_v1.py`) outputting pass/fail JSON receipts under `evals/`.

## [0.2.2] - 2026-12-07
### Added
- Resumable batched OpenRouter teacher labeling (`nvidia/nemotron-3-ultra-550b-a55b:free`) across all `5,097` filings (base + 44-stock distress/IBC slice + 86-stock multibagger slice, `0` holdout overlap).
- Experimental `stock_regime_v1` 11th task (`build_regime_experiment.py`): max-context multi-filing + credit ratings + promoter pledge + `exchange_results` + `fund_snapshot` bundles (`393` train/val rows + `87` eval rows across `30` completely unseen companies).
- Live progress monitor (`scripts/status.py`), deterministic cleanup (`scripts/clean_datasets.py`), pre-training dataset audit (`scripts/audit_datasets.py`), and `docs/DATASET_AUDIT_v0.2.2.md`.
- Stratified `90/10` `train.jsonl` (`4,938`) and `validation.jsonl` (`552`) split.

## [0.2.1] - 2026-12-07

### Changed
- Added 90/10 validation split, epoch checkpointing (`save_total_limit=3`, `load_best_model_at_end=True`), `EarlyStoppingCallback(patience=2)`, and auto `resume_from_checkpoint` to [`scripts/train_unsloth_gemma4_e4b.py`](scripts/train_unsloth_gemma4_e4b.py) and [`scripts/train_unsloth_gemma4_e4b.ipynb`](scripts/train_unsloth_gemma4_e4b.ipynb).

## [0.2.0] - 2026-12-07

### Added
- Added [`scripts/label_dataset.py`](scripts/label_dataset.py) with deterministic `conclude` (`275`) and `smart_decision` (`275`) ground-truth labeling from `market_research.sqlite` fundamentals plus resumable Ollama teacher labeling (`--teacher-limit`) for remaining `source_indexed` tasks.
- Updated [`datasets/manifest.json`](datasets/manifest.json) and [`datasets/dataset_review.csv`](datasets/dataset_review.csv) to `949` labeled rows (`order_v1: 148`, `corporate: 251`, `conclude: 275`, `smart_decision: 275`; `0` holdout overlap).

## [0.1.0] - 2026-12-07

### Added
- Initialized repository structure (`datasets/`, `scripts/`, `modelfiles/`, `evals/`, `docs/`) and `.gitignore` excluding binary weights/GGUFs/checkpoints.
- Added [`docs/MODEL_SPEC.md`](docs/MODEL_SPEC.md) with consolidated `gemma-4-E4B-it` multi-task requirements (`order_v1`, `capacity_v1`, `guidance_v1`, `conclude`, `corporate`, `smart_decision`, `concall_v1`, `results_v1`, `rating_v1`, `filing_v1`), holdout guardrails, and multimodal policy (vision ON, audio/video OFF).
- Added [`docs/SOP.md`](docs/SOP.md) documenting holdout verification, cloud `16 GB+` Unsloth QLoRA training, local `llama.cpp` quantization (`Q4_K_M` / `IQ4_XS`), GitHub vs. Hugging Face Hub (`maxh8086`) split, default Ollama context window policy, and the FFmpeg + `faster-whisper` (STT/ASR) concall ingestion plan.
- Added holdout-safe dataset builder, `251–275` samples/task index with `source_ref`, and GitHub-viewable `dataset_review.csv`.
- Added 9-section Colab/Kaggle Unsloth QLoRA notebook (`scripts/train_unsloth_gemma4_e4b.ipynb`), local `llama.cpp` GGUF + Ollama packaging script (`scripts/package_gguf_ollama.ps1`), `modelfiles/Modelfile.template`, and Hugging Face Hub sync helper (`scripts/hf_sync.py`).
- Added [`VERSION`](VERSION) (`0.1.0`) and this [`CHANGELOG.md`](CHANGELOG.md).
