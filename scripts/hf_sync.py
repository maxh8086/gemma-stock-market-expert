"""Hugging Face Hub sync helper for public dataset and model repos."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def _git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
        ).strip()
    except Exception:
        return "unknown"


def _hf_token() -> str | None:
    # Prefer GEMMA_HF_TOKEN (scoped write token for gemma-stock-market-expert repos); fall back to HF_TOKEN.
    return os.environ.get("GEMMA_HF_TOKEN") or os.environ.get("HF_TOKEN") or None


def upload_dataset(hf_user: str, dataset_dir: Path, message: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=_hf_token())
    repo_id = f"{hf_user}/gemma-stock-market-expert-data"
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
        ignore_patterns=[".gitkeep", "raw/**"],
    )
    print(f"Uploaded dataset to https://huggingface.co/datasets/{repo_id} ({commit_info.oid})")
    return str(commit_info.oid)


def upload_model(
    hf_user: str,
    weights_dir: Path,
    repo_dir: Path,
    dataset_rev: str,
    message: str,
) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=_hf_token())
    repo_id = f"{hf_user}/gemma-stock-market-expert"
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)

    git_sha = _git_sha(repo_dir)
    card = f"""---
base_model: unsloth/gemma-4-E4B-it
datasets:
- {hf_user}/gemma-stock-market-expert-data
tags:
- gemma4
- finance
- indian-equities
- qlora
- ollama
---

# gemma-stock-market-expert

Multi-task QLoRA (`r=16`) fine-tune of `unsloth/gemma-4-E4B-it` for Indian exchange filings (`order_v1`, `capacity_v1`, `guidance_v1`, `conclude`, `corporate`, `smart_decision`, `concall_v1`, `results_v1`, `rating_v1`, `filing_v1`).

- **GitHub recipe commit:** https://github.com/maxh8086/gemma-stock-market-expert/commit/{git_sha}
- **HF dataset revision:** `{dataset_rev}`
- **Stock `Q4_K_M` baseline:** `41/48` (`85.4%`) on `finding27d`, `40/50` (`80.0%`) on `finding27e` (`3.09 GB` VRAM, `4.16–4.27s` warm avg).
"""
    readme_path = weights_dir / "README.md"
    readme_path.write_text(card, encoding="utf-8")

    commit_info = api.upload_folder(
        folder_path=str(weights_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=message,
    )
    print(f"Uploaded model to https://huggingface.co/{repo_id} ({commit_info.oid})")
    return str(commit_info.oid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync datasets or model weights to public HF Hub repos.")
    parser.add_argument("target", choices=["dataset", "model"])
    parser.add_argument("--hf-user", required=True, help="Hugging Face username/org")
    parser.add_argument("--path", required=True, help="Local directory to upload")
    parser.add_argument("--dataset-rev", default="main", help="HF dataset revision SHA for model card")
    parser.add_argument("--message", default="chore: sync artifact", help="HF Hub commit message")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent.parent
    local_dir = Path(args.path).resolve()
    if args.target == "dataset":
        upload_dataset(args.hf_user, local_dir, args.message)
    else:
        upload_model(args.hf_user, local_dir, repo_dir, args.dataset_rev, args.message)


if __name__ == "__main__":
    main()
