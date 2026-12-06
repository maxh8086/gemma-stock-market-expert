# Standard Operating Procedure (`gemma-stock-market-expert`)

## 1. Holdout Guardrail (Mandatory)
- Never include any `seq_id` or same-company/same-date filing from `Market-Scanner/data/research/finding27d` (`48` filings) or `finding27e` (`50` filings) in any training split.
- Always run the overlap check script before training or uploading a dataset revision.

## 2. Multi-Task Dataset Format
- Base model: `unsloth/gemma-4-E4B-it` (`gemma-4` chat template, `enable_thinking=False` for structured extraction tasks).
- Multimodal policy: **Vision ON (`finetune_vision_layers=True`)**, **Audio & Video OFF** (unused/disabled). Include rendered PDF page images alongside `pypdf` text on table-heavy/scanned filings (`results_v1`, `capacity_v1`, `rating_v1`, `order_v1` image annexures).
- Task mix (`250–300` samples per task type, `2,500–3,000` total, with original file/source references in `datasets/dataset_review.csv`): `order_v1`, `capacity_v1`, `guidance_v1`, `conclude`, `corporate`, `smart_decision`, `concall_v1`, `results_v1`, `rating_v1`, `filing_v1`.

## 3. Cloud Training (Free 16 GB+ GPU: Colab T4 / Kaggle 2x T4 / Modal L4)
- Keep `.env` and private keys off cloud notebooks (train only on public NSE/BSE filings).
- Config: `FastVisionModel.from_pretrained(..., max_seq_length=2048, load_in_4bit=True)`, `get_peft_model(..., finetune_vision_layers=True, finetune_language_layers=True, r=16, lora_alpha=32, lora_dropout=0.0)`, `SFTTrainer` (`batch_size=1`, `grad_accum=4`, `epochs=3`, `lr=2e-4`, `optim="paged_adamw_8bit"`).
- Export only the `~65 MB` LoRA adapter (or F16 GGUF LoRA) from cloud.

## 4. Local Merge, Quantization (`llama.cpp`) & Ollama Packaging
- Convert/merge locally using `C:\Users\vaibh\Downloads\Projects\llama.cpp` via [`scripts/package_gguf_ollama.ps1`](../scripts/package_gguf_ollama.ps1):
  - `convert_lora_to_gguf.py` / `convert_hf_to_gguf.py` + `llama-quantize.exe` (`Q4_K_M` / `IQ4_XS`).
- Package in `modelfiles/` (keep Ollama default context window — omit `PARAMETER num_ctx` — with `num_gpu 99`, `temperature 0.0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=1`).

## 5. Evaluation & GitHub / Hugging Face Hub Split
- Benchmark against stock `hf.co/unsloth/gemma-4-E4B-it-GGUF:Q4_K_M` (`41/48` on `finding27d`, `40/50` on `finding27e`) using `score_first.py`.
- **Use both GitHub and Hugging Face Hub with strict separation of concerns:**
  - **GitHub (Code, Docs & Recipes — text only, public):** Track `scripts/`, `docs/` (`SOP.md`, `MODEL_SPEC.md`), `modelfiles/`, `evals/`, and eval scorecards. Keep `*.gguf`, `*.safetensors`, `*.bin`, checkpoints, `.env`/secrets, and raw PDFs/images excluded via `.gitignore`.
  - **Hugging Face Hub (Datasets & Weights — public):**
    - **HF Dataset repo** (`maxh8086/gemma-stock-market-expert-data`): versioned multi-task JSONL + rendered PDF page images (`v1`, `v2`, etc.).
    - **HF Model repo** (`maxh8086/gemma-stock-market-expert`): `~65 MB` `r=16` LoRA adapter, merged/quantized GGUFs (`Q4_K_M`, `IQ4_XS`), and a model card recording the exact **GitHub commit SHA** + **HF dataset revision** used to train it.
- **Workflow:** Cloud training (Colab/Kaggle) clones code from GitHub, authenticates via `GEMMA_HF_TOKEN` (Colab/Kaggle Secrets or env var), pulls the dataset from HF Hub, and pushes only the trained LoRA adapter back to HF Hub; local Ollama pulls the quantized build via `ollama pull hf.co/maxh8086/gemma-stock-market-expert:Q4_K_M`.

## 6. Concall Audio/Video Ingestion Plan (FFmpeg + STT/ASR -> Text + Key Slides)
- **Why decouple STT from `gemma-4-E4B-it`:** Feeding raw 45–60 min concall audio/video into Gemma 4 blows past `8 GB` VRAM via visual/audio token explosion (`16–24 GB+` needed), lacks mature GGUF audio support in Ollama, and degrades numeric accuracy on Indian accents/Hinglish. Keeping `gemma-4-E4B-it` focused on **Text + Key Slide Images** preserves `~4.6–5.5 GB` local VRAM and free `16 GB` cloud training.
- **Step 1 — FFmpeg Extraction (0 GB GPU VRAM):**
  - Extract mono 16 kHz WAV audio (`ffmpeg -i concall.mp4 -vn -ac 1 -ar 16000 audio.wav`).
  - For video concalls/presentations, extract only **changed slide frames** via FFmpeg scene-change filter (`select='gt(scene,0.3)'`) rather than dense FPS sampling (~10–25 PNGs instead of thousands of frames).
- **Step 2 — Local STT / ASR (`faster-whisper`, ~1.5–2.5 GB VRAM):**
  - Transcribe `audio.wav` sequentially with `faster-whisper` (`large-v3-turbo` or `medium`, `int8`/`float16`, VAD filter enabled) with timestamped segments, then unload Whisper to free VRAM before LLM inference.
  - Provide an initial-prompt hint with domain/company terms (`EBITDA`, `PAT`, `crore`, `lakh`, `basis points`, ticker/management names) to minimize numeric/acronym transcription errors.
- **Step 3 — Map-Reduce `concall_v1` Extraction (`gemma-4-E4B-it`, ~4.6–5.5 GB VRAM):**
  - Chunk the timestamped transcript into **`3K–6K` token sections** (separating prepared remarks vs. Q&A where detectable) + attach relevant changed slide PNGs.
  - Run `gemma-stock-market-expert` (`concall_v1`) per chunk, then merge into a single structured concall summary (demand outlook, margin/capex commentary, guidance, Q&A risks, management tone).

## References
- Repository overview: [`README.md`](../README.md) (https://github.com/maxh8086/gemma-stock-market-expert)
- Model & task spec: [`docs/MODEL_SPEC.md`](MODEL_SPEC.md)
- Scripts & Modelfile: [`scripts/build_dataset.py`](../scripts/build_dataset.py), [`scripts/train_unsloth_gemma4_e4b.py`](../scripts/train_unsloth_gemma4_e4b.py), [`scripts/hf_sync.py`](../scripts/hf_sync.py), [`modelfiles/Modelfile.template`](../modelfiles/Modelfile.template)
- Upstream Market-Scanner baseline log: `Market-Scanner/docs/progress/finding27-fix-regression.md`
