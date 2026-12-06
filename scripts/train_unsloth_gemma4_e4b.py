"""Cloud GPU (Colab T4 / Kaggle 2x T4 / Modal L4) Unsloth QLoRA trainer for gemma-4-E4B-it."""
from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", required=True, help="e.g. <user>/gemma-stock-market-expert-data")
    parser.add_argument("--output-dir", default="outputs/gemma4_e4b_r16_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--push-to-hub", default="", help="Optional HF model repo ID for LoRA push")
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.chat_templates import get_chat_template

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

    tokenizer = get_chat_template(processor.tokenizer, chat_template="gemma-4")
    ds = load_dataset(args.dataset_repo, split="train")

    def _format(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return {"text": text}

    ds = ds.map(_format)
    split_ds = ds.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_ds["train"]
    eval_dataset = split_ds["test"]
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    from transformers import EarlyStoppingCallback
    import glob

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(
            output_dir=args.output_dir,
            dataset_text_field="text",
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
            report_to="none",
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    has_ckpt = bool(glob.glob(os.path.join(args.output_dir, "checkpoint-*")))
    trainer.train(resume_from_checkpoint=has_ckpt)
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}")

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub, private=False)
        tokenizer.push_to_hub(args.push_to_hub, private=False)
        print(f"Pushed LoRA adapter to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
