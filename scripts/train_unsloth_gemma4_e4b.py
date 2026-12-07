"""Cloud GPU (Colab T4 / Kaggle 2x T4 / Modal L4) Unsloth Vision+Text QLoRA trainer for gemma-4-E4B-it."""
from __future__ import annotations

import argparse
import glob
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", required=True, help="e.g. maxh8086/gemma-stock-market-expert-data")
    parser.add_argument("--output-dir", default="outputs/gemma4_e4b_r16_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--push-to-hub", default="", help="Optional HF model repo ID for LoRA push")
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from PIL import Image
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator

    model, processor = FastVisionModel.from_pretrained(
        "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit",
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,   # Keep vision ON for PDF page images & tables (audio/video unused)
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
    )

    FastVisionModel.for_training(model)
    ds_dict = load_dataset(args.dataset_repo)
    if "validation" in ds_dict:
        raw_train, raw_eval = ds_dict["train"], ds_dict["validation"]
    else:
        split_ds = ds_dict["train"].train_test_split(test_size=0.1, seed=42)
        raw_train, raw_eval = split_ds["train"], split_ds["test"]

    def _to_vision_messages(example):
        user_text = example["messages"][0]["content"]
        assistant_text = example["messages"][-1]["content"]
        content = []
        for img_path in (example.get("image_paths") or []):
            if img_path and os.path.exists(img_path):
                content.append({"type": "image", "image": Image.open(img_path).convert("RGB")})
        content.append({"type": "text", "text": user_text})
        return {
            "messages": [
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
            ]
        }

    train_dataset = [_to_vision_messages(ex) for ex in raw_train]
    eval_dataset = [_to_vision_messages(ex) for ex in raw_eval]
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,
        data_collator=UnslothVisionDataCollator(model, processor),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(
            output_dir=args.output_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            optim="paged_adamw_8bit",
            bf16=use_bf16,
            fp16=not use_bf16,
            max_length=args.max_seq_len,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            report_to="none",
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    has_ckpt = bool(glob.glob(os.path.join(args.output_dir, "checkpoint-*")))
    trainer.train(resume_from_checkpoint=has_ckpt)
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved Vision+Text LoRA adapter to {args.output_dir}")

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub, private=False)
        processor.save_pretrained(args.output_dir)
        processor.push_to_hub(args.push_to_hub, private=False)
        print(f"Pushed LoRA adapter to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
