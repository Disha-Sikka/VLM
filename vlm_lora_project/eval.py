import os
import re
import torch
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

BASE_MODEL = os.getenv("MODEL_ID", "HuggingFaceTB/SmolVLM-256M-Instruct")
ADAPTER = os.getenv("ADAPTER_DIR", "./smolvlm-lora")
N = int(os.getenv("N", "50"))

def normalize(s):
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

def get_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                texts.append(item.get("text", ""))
        return " ".join(texts).strip()
    return ""

print("Loading base model...")
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
base = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL, torch_dtype=dtype, device_map="auto"
)
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()
processor = AutoProcessor.from_pretrained(ADAPTER)
processor.tokenizer.padding_side = "right"

ds = load_dataset(
    "HuggingFaceH4/llava-instruct-mix-vsft",
    split="test",
    streaming=True,
).take(N)

correct = 0
total = 0

for ex in ds:
    user_msg = next((m for m in ex["messages"] if m["role"] == "user"), None)
    assistant_msgs = [m for m in ex["messages"] if m["role"] == "assistant"]
    if not user_msg or not assistant_msgs:
        continue

    question = get_text(user_msg["content"])
    target = get_text(assistant_msgs[-1]["content"])
    images = ex["images"]

    if not question or not images:
        continue

    conversation = [{
        "role": "user",
        "content": [
            {"type": "image", "image": images[0]},
            {"type": "text", "text": question},
        ],
    }]

    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)

    prompt_len = inputs["input_ids"].shape[-1]
    prediction = processor.batch_decode(
        generated[:, prompt_len:], skip_special_tokens=True
    )[0].strip()

    # Lightweight exact-match metric for a small smoke-test evaluation.
    # For open-ended VQA, also inspect qualitative examples.
    if normalize(prediction) == normalize(target):
        correct += 1

    total += 1
    print(f"[{total}/{N}]")
    print("Q:", question[:180])
    print("GT:", target[:180])
    print("PR:", prediction[:180])
    print()

print(f"Exact-match accuracy: {correct / max(total, 1):.3f} ({correct}/{total})")
