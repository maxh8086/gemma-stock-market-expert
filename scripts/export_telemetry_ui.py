"""Export trainer_state.json + LoRA safetensors into TensorBoard & MLflow for local UI visualization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HF trainer_state.json and LoRA weights to TensorBoard & MLflow.")
    parser.add_argument("--trainer-state", default="logs/ckpt1236/trainer_state.json")
    parser.add_argument("--adapter", default="logs/ckpt1236/adapter_model.safetensors")
    parser.add_argument("--tb-dir", default="logs/tb/v1_h200")
    parser.add_argument("--run-name", default="gemma-market-expert-v1-h200")
    args = parser.parse_args()

    state = json.loads(Path(args.trainer_state).read_text(encoding="utf-8"))
    history = state.get("log_history", [])

    # 1. TensorBoard scalars + LoRA weight histograms
    from tensorboard.compat.proto import event_pb2, summary_pb2
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    tb_path = Path(args.tb_dir)
    tb_path.mkdir(parents=True, exist_ok=True)
    writer = EventFileWriter(str(tb_path))

    for entry in history:
        step = int(entry.get("step", 0))
        values = []
        for k in ("loss", "eval_loss", "grad_norm", "learning_rate", "epoch"):
            if k in entry and isinstance(entry[k], (int, float)):
                values.append(summary_pb2.Summary.Value(tag=f"train/{k}", simple_value=float(entry[k])))
        if values:
            writer.add_event(event_pb2.Event(step=step, summary=summary_pb2.Summary(value=values)))

    # Optionally summarize LoRA weight norms from safetensors header/tensors if safetensors installed
    lora_stats: dict[str, float] = {}
    adapter_path = Path(args.adapter)
    if adapter_path.exists():
        try:
            import numpy as np
            from safetensors import safe_open

            norms_a, norms_b = [], []
            with safe_open(str(adapter_path), framework="numpy") as f:
                keys = list(f.keys())
                for k in keys:
                    arr = f.get_tensor(k).astype(np.float32)
                    norm = float(np.linalg.norm(arr))
                    if "lora_A" in k:
                        norms_a.append(norm)
                    elif "lora_B" in k:
                        norms_b.append(norm)
                lora_stats = {
                    "lora_tensor_count": float(len(keys)),
                    "lora_A_mean_l2": float(np.mean(norms_a)) if norms_a else 0.0,
                    "lora_B_mean_l2": float(np.mean(norms_b)) if norms_b else 0.0,
                    "lora_B_max_l2": float(np.max(norms_b)) if norms_b else 0.0,
                }
                step_now = int(state.get("global_step", 0))
                s_vals = [
                    summary_pb2.Summary.Value(tag=f"weights/{k}", simple_value=v)
                    for k, v in lora_stats.items()
                ]
                writer.add_event(event_pb2.Event(step=step_now, summary=summary_pb2.Summary(value=s_vals)))
        except Exception as exc:
            print(f"Skipping safetensors weight summary: {exc}")

    writer.flush()
    writer.close()

    # 2. MLflow tracking run
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("gemma-market-expert")
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({
            "base_model": "unsloth/gemma-4-E4B-it",
            "gpu": "H200-SXM-141GB",
            "precision": "bf16",
            "lora_r": 16,
            "lora_alpha": 16,
            "batch_size": state.get("train_batch_size", 4),
            "max_steps": state.get("max_steps", 1854),
        })
        for entry in history:
            step = int(entry.get("step", 0))
            m = {k: float(entry[k]) for k in ("loss", "eval_loss", "grad_norm", "learning_rate") if k in entry and isinstance(entry[k], (int, float))}
            if m:
                mlflow.log_metrics(m, step=step)
        if lora_stats:
            mlflow.log_metrics(lora_stats, step=int(state.get("global_step", 0)))
        mlflow.log_artifact(str(args.trainer_state))

    print(f"Exported {len(history)} log points to TensorBoard ({tb_path}) and MLflow (mlflow.db). LoRA stats: {lora_stats}")


if __name__ == "__main__":
    main()
