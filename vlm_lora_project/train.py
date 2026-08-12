import os
import torch
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = os.getenv("MODEL_ID", "HuggingFaceTB/SmolVLM-256M-Instruct")
DATASET_ID = os.getenv("DATASET_ID", "HuggingFaceH4/llava-instruct-mix-vsft")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./smolvlm-lora")
MAX_STEPS = int(os.getenv("MAX_STEPS", "100"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "2"))
GRAD_ACC = int(os.getenv("GRAD_ACC", "4"))

if not torch.cuda.is_available():
    raise RuntimeError("Please run this on a CUDA GPU. Google Colab -> Runtime -> Change runtime type -> T4/L4 GPU.")

use_bf16 = torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16

print("Loading model:", MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.padding_side = "right"

print("Streaming dataset:", DATASET_ID)
dataset = load_dataset(DATASET_ID, split="train", streaming=True)

# Stream only a small subset so the project can be completed overnight.
# The dataset itself is much larger; this intentionally limits compute.
train_dataset = dataset.take(1000)

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    max_steps=MAX_STEPS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACC,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    logging_steps=10,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    bf16=use_bf16,
    fp16=not use_bf16,
    optim="adamw_torch_fused" if use_bf16 else "adamw_torch",
    report_to="tensorboard",
    max_length=None,  # Important for VLMs: don't truncate image tokens.
    remove_unused_columns=False,
    dataset_kwargs={"skip_prepare_dataset": True},
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    processing_class=processor,
    peft_config=peft_config,
)

print("Starting LoRA fine-tuning...")
trainer.train()

trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

print(f"\nSaved LoRA adapter to: {OUTPUT_DIR}")
print("You can upload this folder to Hugging Face Hub or use it locally with app.py.")
