"""LoRA SFT of Qwen3.5-2B on the Telegram chat reply pairs."""

import argparse
import json
import os
import time

import torch
from datasets import load_dataset
from unsloth import FastModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer

BASE = r"C:\Work\VULPES"
MODEL = os.path.join(BASE, "models", "qwen3.5-2b")
DATA = os.path.join(BASE, "TGDATA", "processed")
OUT = os.path.join(BASE, "models", "qwen_tg_lora")

LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    if args.smoke:
        args.max_steps = 3 if args.max_steps < 0 else args.max_steps
        args.out = os.path.join(BASE, "models", "qwen_tg_smoke")
        args.accum = 2

    t0 = time.time()
    print(f"[setup] loading model {MODEL}", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=args.max_length,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=LORA_TARGETS,
        use_gradient_checkpointing="unsloth",
        random_state=42,
        max_seq_length=args.max_length,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[setup] trainable {trainable/1e6:.2f}M / total {total/1e9:.3f}B, vram {torch.cuda.memory_allocated()/1e9:.2f} GB, {time.time()-t0:.1f}s", flush=True)

    print("[data] loading jsonl", flush=True)
    ds = load_dataset("json", data_files={
        "train": os.path.join(DATA, "train_text.jsonl"),
        "val": os.path.join(DATA, "val_text.jsonl"),
    })
    train_ds = ds["train"]
    val_ds = ds["val"]
    if args.smoke:
        train_ds = train_ds.select(range(min(2000, len(train_ds))))
        eval_ds = None
    else:
        eval_ds = val_ds.select(range(min(1000, len(val_ds))))
    print(f"[data] train={len(train_ds)} eval={0 if eval_ds is None else len(eval_ds)}", flush=True)

    if args.smoke:
        eval_strategy = "no"
        eval_steps = None
        save_strategy = "no"
        save_steps = None
        logging_steps = 1
    else:
        eval_strategy = "steps"
        eval_steps = 200
        save_strategy = "steps"
        save_steps = 200
        logging_steps = 10

    cfg = SFTConfig(
        output_dir=args.out,
        dataset_text_field="text",
        max_length=args.max_length,
        packing=True,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20 if not args.smoke else 1,
        optim="adamw_torch",
        weight_decay=0.01,
        logging_steps=logging_steps,
        logging_first_step=True,
        bf16=True,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        eval_on_start=not args.smoke,
        save_strategy=save_strategy,
        save_steps=save_steps,
        save_total_limit=4,
        load_best_model_at_end=not args.smoke,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=42,
        dataset_num_proc=1,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=cfg,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    print(f"[train] start, {time.time()-t0:.1f}s since launch", flush=True)
    trainer.train()
    print(f"[train] done, vram peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB, {time.time()-t0:.1f}s", flush=True)

    if not args.smoke:
        final = os.path.join(BASE, "models", "qwen_tg_lora")
        trainer.save_model(final)
        tokenizer.save_pretrained(final)
        with open(os.path.join(final, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump({
                "base": MODEL,
                "train_examples": len(train_ds),
                "eval_examples": len(eval_ds),
                "epochs": args.epochs,
                "lr": args.lr,
                "rank": args.rank,
                "alpha": args.alpha,
                "max_length": args.max_length,
                "accum": args.accum,
                "trainable_params": trainable,
                "total_params": total,
                "log_history": trainer.state.log_history,
            }, f, ensure_ascii=False, indent=2)
        print("[save] saved to", final, flush=True)


if __name__ == "__main__":
    main()
