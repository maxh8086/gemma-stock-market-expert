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

---

## 6. Cloud & Corporate Platform Mapping (`Modal` vs. `AWS` vs. `Azure`)

Every layer of this solo/open-weight LLMOps stack maps directly to enterprise **AWS** and **Azure** equivalents for corporate deployment (private VPC/VNet, KMS/Key Vault, and IAM/Entra ID auditability):

| Our Stack | Corporate AWS Equivalent | Corporate Azure Equivalent | Enterprise Purpose | How Companies Use It |
|---|---|---|---|---|
| **Modal Ephemeral `H200` Container** (`train_modal.py`) | **SageMaker Training Jobs** *(or EKS + Karpenter / AWS Batch)* | **Azure Machine Learning (AML) Jobs / Compute Clusters** *(or AKS)* | Scale-to-zero GPU jobs (`per-second` billing), spot resume checkpoints, private **VPC / VNet**. | Spin up ephemeral GPU containers from CI/notebooks, read from private cloud storage, resume from spot checkpoints, and tear down at zero idle cost. |
| **Hugging Face Dataset & Model Hub** | **S3 (versioned) + SageMaker Model Registry** | **Azure Blob / ADLS Gen2 + AML Data Assets & Model Registry** | Versioned datasets & models encrypted with **KMS / Key Vault** and audited via **IAM / Entra ID**. | Store proprietary training splits, LoRA weights, and GGUFs inside private VPC/VNet storage with strict RBAC and regulatory audit trails. |
| **`train_v1.yaml` + `eval_v1.py` Gate** | **SageMaker Pipelines** | **Azure ML Pipelines** *(or Azure DevOps / GitHub Actions + AML)* | Automated `Train -> Eval Gate -> Approve` before promotion. | Require automated accuracy, schema, and latency checks to pass (`PendingManualApproval -> Approved`) before any model reaches prod. |
| **No-Code Managed Fine-Tuning** | **Amazon Bedrock Fine-Tuning / Custom Model Import** | **Azure AI Foundry (Managed Fine-Tuning)** | Managed LoRA/SFT directly from cloud storage without custom PyTorch/Unsloth scripts. | Fine-tune approved foundation models without managing GPU clusters or Docker images when standard text/JSON LoRA suffices. |
| **Ollama Local Serving** | **SageMaker Endpoints / ECS / EKS** (`vLLM`, `TGI`) | **Azure ML Managed Online Endpoints / Foundry / AKS** (`vLLM`) | Managed autoscaling endpoints behind private networking with telemetry (`CloudWatch` / `Azure Monitor`). | Serve quantized weights behind internal load balancers with canary traffic splitting, instant rollback, and latency/error alerts. |

**Cost & GPU Choice Tradeoff:**
- **Modal (`1x H200` `\$4.99/hr`):** Ideal for solo/R&D — zero quota tickets, instant `1x H200` / `A100` (`~\$1.50` per full `bf16` run).
- **AWS (`P5`/`P5e`):** `H100`/`H200` are primarily `8x GPU` nodes (`~\$63–\$98/hr`), with single-GPU `L4`/`A10G` (`G6`/`G5`) at `~\$0.80–\$1.20/hr`.
- **Azure (`NDv5` / `NC40ads_H100_v5`):** Offers both `8x H200` and single `1x H100` VMs (requires enterprise GPU quota approval).

---

## 7. Local Telemetry, Gradients & Weight Visualization (`TensorBoard`, `MLflow`, `Netron`)

All open-source local observability tools are installed via [`scripts/setup_venv.ps1`](../scripts/setup_venv.ps1) / [`requirements.txt`](../requirements.txt) and populated from Modal `checkpoint-*` artifacts via [`scripts/export_telemetry_ui.py`](../scripts/export_telemetry_ui.py):

| Tool | Local URL | What It Visualizes | Launch Command |
|---|---|---|---|
| **TensorBoard** | `http://127.0.0.1:6006` | Step-by-step `train/loss`, `eval_loss`, `grad_norm`, `learning_rate`, and LoRA norm scalars. | `.\.venv\Scripts\tensorboard.exe --logdir logs/tb --host 127.0.0.1 --port 6006` |
| **MLflow** | `http://127.0.0.1:5000` | Experiment runs (`gemma-market-expert`), hyperparams, metrics, and `trainer_state.json` artifacts (`sqlite:///mlflow.db`). | `.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000` |
| **Netron** | `http://127.0.0.1:8088` | Interactive tensor graph of `adapter_model.safetensors` (`r=16` `lora_A`/`lora_B` shapes) and quantized GGUFs. | `.\.venv\Scripts\python.exe -c "import netron; netron.start('logs/ckpt1236/adapter_model.safetensors', address=('127.0.0.1', 8088), browse=False)"` |

### Reference Screenshots (`v1.0` `H200` `checkpoint-1236` — `loss=0.2402`, `eval_loss=0.2877`, `grad_norm=0.2221`)

- **TensorBoard Scalars:** ![TensorBoard Scalars](assets/tensorboard_v1_h200.png)
- **MLflow Model Metrics:** ![MLflow Model Metrics](assets/mlflow_v1_h200.png)
### Tooling Choice Clarification (Avoid Redundancy)
- **Primary Experiment Tracker — MLflow:** Tracks hyperparameters, `eval_v1` pass/fail gates, `trainer_state.json` artifacts, and run-to-run comparisons (`v1` vs. `v2`) cleanly in one UI. *(TensorBoard overlaps on scalar plots and is optional.)*
- **Graph Viewer — Netron:** Use **Netron** on the final merged/quantized **`IQ4_XS` `.gguf`** (to verify `IQ4_XS` block types & vision projector wiring), not on `.safetensors` LoRA adapters (which are flat weight dictionaries with no computation graph).

### LoRA Weight, Heatmap & Effective-Rank Inspector (`scripts/inspect_lora_weights.py`)
[`scripts/inspect_lora_weights.py`](../scripts/inspect_lora_weights.py) inspects `adapter_model.safetensors` directly via QR-SVD (exact singular values of `ΔW = B @ A` without materializing full matrices) and outputs [`docs/assets/lora_weight_analysis.png`](assets/lora_weight_analysis.png):

- **Observed `H200` `checkpoint-1236` Diagnostics (`372` LoRA pairs, `0` `NaN`/`Inf`):**
  - **Vision (`114` pairs):** `mean ||ΔW||_F = 0.3965` — confirms the Vision encoder actively adapted to our `7,383` rendered PDF page PNGs.
  - **Language (`258` pairs):** `mean ||ΔW||_F = 1.4787` — peak adaptation concentrated in upper transformer MLP `gate_proj` (`layers 32, 33, 38, 39` at `3.97–4.15` Frobenius norm), where domain reasoning and structured JSON formatting live.
  - **Rank Utilization (`r=16`):** Attention (`k_proj: 11.82`, `o_proj: 11.00`, `v_proj: 9.77`, `q_proj: 9.42`) and `embedding_projection` (`12.69`) / `linear` (`12.76`) utilize ~60–80% of rank `16`, confirming `r=16` is well-sized (neither under-utilized nor bottlenecked).
- **LoRA Weight & Rank Analysis:** ![LoRA Weight & Rank Analysis](assets/lora_weight_analysis.png)


