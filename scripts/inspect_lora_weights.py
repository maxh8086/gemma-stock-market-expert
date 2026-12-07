"""Inspect LoRA safetensors: layer heatmaps, Vision vs Language adaptation, and r=16 effective rank."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open


def _exact_delta_svd(A: np.ndarray, B: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Compute ||B @ A||_F and exact singular values via thin QR without materializing B @ A."""
    _, ra = np.linalg.qr(A.T, mode="reduced")
    _, rb = np.linalg.qr(B, mode="reduced")
    core = rb @ ra.T
    svals = np.linalg.svd(core, compute_uv=False)
    frob = float(np.sqrt(np.sum(svals ** 2)))
    p = svals / (np.sum(svals) + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    return frob, eff_rank, svals


def _parse_key(key: str) -> tuple[str, int | None, str]:
    branch = "vision" if "vision" in key else ("projector" if "embed_vision" in key or "multi_modal" in key else "language")
    m_layer = re.search(r"layers\.(\d+)\.", key)
    layer_idx = int(m_layer.group(1)) if m_layer else None
    m_mod = re.search(r"\.([a-z_]+)\.lora_[AB]\.weight$", key)
    mod = m_mod.group(1) if m_mod else "other"
    return branch, layer_idx, mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LoRA weights and generate diagnostic heatmap PNG.")
    parser.add_argument("--adapter", default="logs/ckpt1236/adapter_model.safetensors")
    parser.add_argument("--out-img", default="docs/assets/lora_weight_analysis.png")
    parser.add_argument("--out-json", default="logs/ckpt1236/lora_analysis.json")
    args = parser.parse_args()

    adapter_path = Path(args.adapter)
    pairs: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    vals_a, vals_b = [], []

    with safe_open(str(adapter_path), framework="numpy") as f:
        for k in f.keys():
            arr = f.get_tensor(k).astype(np.float32)
            assert np.isfinite(arr).all(), f"Non-finite weights in {k}"
            base = re.sub(r"\.lora_[AB]\.weight$", "", k)
            if k.endswith(".lora_A.weight"):
                pairs[base]["A"] = arr
                vals_a.append(arr.ravel()[:2000])
            elif k.endswith(".lora_B.weight"):
                pairs[base]["B"] = arr
                vals_b.append(arr.ravel()[:2000])

    rows = []
    by_branch: dict[str, list[float]] = defaultdict(list)
    by_mod_rank: dict[str, list[float]] = defaultdict(list)
    heat_dict: dict[tuple[int, str], float] = {}

    for base, ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            continue
        frob, eff_rank, _ = _exact_delta_svd(ab["A"], ab["B"])
        branch, layer_idx, mod = _parse_key(base + ".lora_A.weight")
        rows.append({"module": base, "branch": branch, "layer": layer_idx, "op": mod, "delta_frob": frob, "eff_rank": eff_rank})
        by_branch[branch].append(frob)
        by_mod_rank[mod].append(eff_rank)
        if branch == "language" and layer_idx is not None:
            heat_dict[(layer_idx, mod)] = frob

    top5 = sorted(rows, key=lambda r: r["delta_frob"], reverse=True)[:5]
    summary = {
        "total_lora_pairs": len(rows),
        "nan_or_inf_tensors": 0,
        "by_branch_mean_delta_frob": {b: round(float(np.mean(v)), 4) for b, v in by_branch.items()},
        "by_branch_counts": {b: len(v) for b, v in by_branch.items()},
        "mean_effective_rank_out_of_16": {m: round(float(np.mean(v)), 2) for m, v in sorted(by_mod_rank.items())},
        "top5_adapted_layers": top5,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Plot 4-panel dark diagnostic figure
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    fig.suptitle("Gemma-4 E4B LoRA (r=16) Weight & Rank Diagnostics — H200 checkpoint-1236", fontsize=13, fontweight="bold")

    # Panel 1: Layer x Module Heatmap (Language blocks)
    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    max_l = max((k[0] for k in heat_dict), default=0)
    mat = np.zeros((max_l + 1, len(mods)))
    for (li, m), val in heat_dict.items():
        if m in mods:
            mat[li, mods.index(m)] = val
    im = axes[0, 0].imshow(mat.T, aspect="auto", cmap="magma")
    axes[0, 0].set_yticks(range(len(mods)))
    axes[0, 0].set_yticklabels(mods, fontsize=8)
    axes[0, 0].set_xlabel("Transformer Layer")
    axes[0, 0].set_title("Language LoRA Adaptation ||dW||_F Heatmap")
    fig.colorbar(im, ax=axes[0, 0], fraction=0.046)

    # Panel 2: Vision vs Language adaptation norm
    branches = list(by_branch.keys())
    means = [float(np.mean(by_branch[b])) for b in branches]
    axes[0, 1].bar(branches, means, color=["#60a5fa", "#34d399", "#f59e0b"][: len(branches)])
    axes[0, 1].set_ylabel("Mean ||dW||_F")
    axes[0, 1].set_title("Vision vs Language LoRA Adaptation Strength")

    # Panel 3: Effective Rank utilization (out of 16)
    m_keys = sorted(by_mod_rank.keys())
    m_ranks = [float(np.mean(by_mod_rank[m])) for m in m_keys]
    axes[1, 0].barh(m_keys, m_ranks, color="#a78bfa")
    axes[1, 0].axvline(16.0, color="#ef4444", linestyle="--", linewidth=1, label="Max r=16")
    axes[1, 0].set_xlabel("Mean Effective Rank (Entropy)")
    axes[1, 0].set_title("LoRA Rank Utilization by Projection")
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Weight Histograms (lora_A vs lora_B)
    flat_a = np.concatenate(vals_a)
    flat_b = np.concatenate(vals_b)
    axes[1, 1].hist(flat_a, bins=60, alpha=0.65, label="lora_A", color="#38bdf8", density=True)
    axes[1, 1].hist(flat_b, bins=60, alpha=0.65, label="lora_B", color="#f472b6", density=True)
    axes[1, 1].set_xlabel("Weight Value")
    axes[1, 1].set_title("lora_A vs lora_B Weight Distribution (0 NaN/Inf)")
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    out_img = Path(args.out_img)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_img)
    plt.close(fig)
    print(f"Saved {out_img}")


if __name__ == "__main__":
    main()
