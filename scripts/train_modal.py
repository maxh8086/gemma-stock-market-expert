"""Run full bf16 LoRA fine-tuning on Modal H200/H100, export IQ4_XS GGUF, and push to Hugging Face Hub."""
from __future__ import annotations

import os
import modal

APP_NAME = "gemma-market-expert-h200"
app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name("gemma-market-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential", "cmake", "curl", "libcurl4-openssl-dev")
    .pip_install(
        "unsloth",
        "trl",
        "peft",
        "bitsandbytes",
        "datasets",
        "huggingface_hub",
        "pyyaml",
        "pillow",
        "torch",
        "transformers",
        "accelerate",
    )
    .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
)


@app.function(
    image=image,
    gpu="H200",
    timeout=60 * 180,
    volumes={"/cache": cache_vol},
    secrets=[modal.Secret.from_name("gemma-hf-secret")],
)
def train_and_export(quant_method: str = "iq4_xs", bf16_lora: bool = True) -> dict:
    import glob
    import json
    import subprocess
    from datetime import datetime, timezone

    import torch
    import yaml
    from unsloth import FastVisionModel  # Must be imported before transformers/trl/peft
    from unsloth.trainer import UnslothVisionDataCollator
    from huggingface_hub import HfApi, login, snapshot_download
    from PIL import Image
    from transformers import EarlyStoppingCallback, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    hf_token = os.environ.get("GEMMA_HF_TOKEN") or os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    repo_dir = "/root/gemma-stock-market-expert"
    subprocess.run(
        ["git", "clone", "https://github.com/maxh8086/gemma-stock-market-expert.git", repo_dir],
        check=True,
    )
    os.chdir(repo_dir)

    with open("configs/train_v1.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_repo = cfg["lineage"]["dataset_repo"]
    ds_rev = cfg["lineage"]["dataset_revision"]
    model_repo = cfg["packaging"]["hf_model_repo"]
    ds_dir = f"/cache/datasets/{ds_rev[:8]}"
    out_dir = "/cache/outputs/gemma-market-expert-v1"
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    if not os.path.exists(os.path.join(ds_dir, "train.jsonl")):
        snapshot_download(
            repo_id=ds_repo,
            repo_type="dataset",
            revision=ds_rev,
            local_dir=ds_dir,
            allow_patterns=["train.jsonl", "validation.jsonl", "images/*.png", "manifest.json"],
        )
        cache_vol.commit()

    with open(os.path.join(ds_dir, "train.jsonl"), "r", encoding="utf-8") as f:
        raw_train = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(ds_dir, "validation.jsonl"), "r", encoding="utf-8") as f:
        raw_eval = [json.loads(l) for l in f if l.strip()]

    # Full bf16 LoRA on H200 (141 GB VRAM) avoids 4-bit quantization noise before IQ4_XS export
    model, processor = FastVisionModel.from_pretrained(
        cfg["lineage"]["base_model"],
        max_seq_length=2048,
        load_in_4bit=not bf16_lora,
        dtype=torch.bfloat16,
        use_gradient_checkpointing="unsloth",
    )

    lora_cfg = cfg["model"]["lora"]
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias="none",
        random_state=cfg["seed"],
    )
    FastVisionModel.for_training(model)

    def to_vision(ex: dict) -> dict:
        content = []
        for img_path in (ex.get("image_paths") or [])[:2]:
            local_p = img_path if os.path.exists(img_path) else os.path.join(ds_dir, img_path)
            if os.path.exists(local_p):
                im = Image.open(local_p).convert("RGB")
                im.thumbnail((1024, 1024))
                content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": ex["messages"][0]["content"]})
        return {
            "messages": [
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": ex["messages"][-1]["content"]}]},
            ]
        }

    class LazyVisionList(list):
        def __init__(self, rows: list[dict]):
            super().__init__()
            self._rows = rows
        def __len__(self) -> int:
            return len(self._rows)
        def __getitem__(self, idx):
            if isinstance(idx, slice):
                return [to_vision(r) for r in self._rows[idx]]
            return to_vision(self._rows[idx])
        def __iter__(self):
            for r in self._rows:
                yield to_vision(r)

    class VolumeCommitCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            cache_vol.commit()

    t_cfg = cfg["training"]
    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,
        data_collator=UnslothVisionDataCollator(model, processor),
        train_dataset=LazyVisionList(raw_train),
        eval_dataset=LazyVisionList(raw_eval),
        args=SFTConfig(
            output_dir=out_dir,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            num_train_epochs=t_cfg["num_train_epochs"],
            learning_rate=t_cfg["learning_rate"],
            lr_scheduler_type=t_cfg["lr_scheduler_type"],
            warmup_steps=50,
            optim="adamw_torch_fused",
            bf16=True,
            max_length=2048,
            logging_steps=10,
            eval_strategy=t_cfg["eval_strategy"],
            eval_steps=t_cfg["eval_steps"],
            save_strategy=t_cfg["save_strategy"],
            save_steps=t_cfg["save_steps"],
            save_total_limit=t_cfg["save_total_limit"],
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            seed=cfg["seed"],
            report_to="none",
        ),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=t_cfg["early_stopping_patience"]),
            VolumeCommitCallback(),
        ],
    )

    has_ckpt = bool(glob.glob(os.path.join(out_dir, "checkpoint-*")))
    stats = trainer.train(resume_from_checkpoint=has_ckpt)
    cache_vol.commit()

    lora_dir = os.path.join(out_dir, "lora")
    model.save_pretrained(lora_dir)
    processor.save_pretrained(lora_dir)

    gguf_dir = os.path.join(out_dir, "gguf")
    save_kw = {"quantization_method": quant_method}
    if quant_method.lower().startswith("iq"):
        save_kw["imatrix_file"] = True
    model.save_pretrained_gguf(gguf_dir, processor, **save_kw)
    cache_vol.commit()

    manifest = {
        "run_name": cfg["run_name"],
        "gpu": "H200",
        "bf16_lora": bf16_lora,
        "quant_method": quant_method,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_git_sha": git_sha,
        "dataset_revision": ds_rev,
        "metrics": getattr(stats, "metrics", {}),
    }
    manifest_path = os.path.join(gguf_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if hf_token:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=model_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=lora_dir,
            path_in_repo="lora",
            repo_id=model_repo,
            repo_type="model",
            commit_message=f"feat(weights): upload v1 H200 bf16 LoRA ({ds_rev[:8]})",
        )
        api.upload_folder(
            folder_path=gguf_dir,
            repo_id=model_repo,
            repo_type="model",
            commit_message=f"feat(gguf): upload gemma-4-e4b-it-market-expert {quant_method} GGUF",
        )
    return manifest


@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 30,
    volumes={"/cache": cache_vol},
    secrets=[modal.Secret.from_name("gemma-hf-secret")],
)
def export_cached_lora_gguf(quant_method: str = "iq4_xs") -> dict:
    """Merge already-trained LoRA from /cache, quantize (with imatrix for IQ4_XS), and push to HF."""
    import json
    import subprocess
    from datetime import datetime, timezone

    import torch
    import yaml
    from unsloth import FastVisionModel
    from huggingface_hub import HfApi, login

    hf_token = os.environ.get("GEMMA_HF_TOKEN") or os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    repo_dir = "/root/gemma-stock-market-expert"
    if not os.path.exists(repo_dir):
        subprocess.run(
            ["git", "clone", "https://github.com/maxh8086/gemma-stock-market-expert.git", repo_dir],
            check=True,
        )
    os.chdir(repo_dir)
    with open("configs/train_v1.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = "/cache/outputs/gemma-market-expert-v1"
    lora_dir = os.path.join(out_dir, "lora")
    gguf_dir = os.path.join(out_dir, "gguf")
    os.makedirs(gguf_dir, exist_ok=True)
    ds_rev = cfg["lineage"]["dataset_revision"]
    model_repo = cfg["packaging"]["hf_model_repo"]
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    model, processor = FastVisionModel.from_pretrained(
        lora_dir,
        max_seq_length=2048,
        load_in_4bit=False,
        dtype=torch.bfloat16,
    )
    save_kw = {"quantization_method": quant_method}
    if quant_method.lower().startswith("iq"):
        save_kw["imatrix_file"] = True
    model.save_pretrained_gguf(gguf_dir, processor, **save_kw)
    cache_vol.commit()

    state_path = os.path.join(out_dir, "checkpoint-1854", "trainer_state.json")
    metrics = {}
    if os.path.exists(state_path):
        st = json.loads(open(state_path, encoding="utf-8").read())
        metrics = {"global_step": st.get("global_step"), "last_log": (st.get("log_history") or [{}])[-1]}

    manifest = {
        "run_name": cfg["run_name"],
        "gpu": "H200-train + A10G-export",
        "bf16_lora": True,
        "quant_method": quant_method,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_git_sha": git_sha,
        "dataset_revision": ds_rev,
        "metrics": metrics,
    }
    with open(os.path.join(gguf_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if hf_token:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=model_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=lora_dir,
            path_in_repo="lora",
            repo_id=model_repo,
            repo_type="model",
            commit_message=f"feat(weights): upload v1 H200 bf16 LoRA ({ds_rev[:8]})",
        )
        api.upload_folder(
            folder_path=gguf_dir,
            repo_id=model_repo,
            repo_type="model",
            commit_message=f"feat(gguf): upload gemma-4-e4b-it-market-expert {quant_method} GGUF",
        )
    return manifest


@app.local_entrypoint()
def main(quant: str = "iq4_xs", bf16_lora: bool = True, export_only: bool = False) -> None:
    if export_only:
        print(export_cached_lora_gguf.remote(quant_method=quant))
    else:
        print(train_and_export.remote(quant_method=quant, bf16_lora=bf16_lora))
