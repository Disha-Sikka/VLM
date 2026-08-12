import os
import torch
import gradio as gr
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

BASE_MODEL = os.getenv("MODEL_ID", "HuggingFaceTB/SmolVLM-256M-Instruct")
ADAPTER_DIR = os.getenv("ADAPTER_DIR", "./smolvlm-lora")
ADAPTER_ID = os.getenv("ADAPTER_ID", "")

dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

print("Loading base model...")
base = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL,
    torch_dtype=dtype,
    device_map="auto",
)

adapter_source = ADAPTER_ID if ADAPTER_ID else ADAPTER_DIR
print("Loading LoRA adapter:", adapter_source)
model = PeftModel.from_pretrained(base, adapter_source)
model.eval()

processor = AutoProcessor.from_pretrained(
    adapter_source if os.path.exists(adapter_source) else BASE_MODEL
)
processor.tokenizer.padding_side = "right"

def answer(image: Image.Image, question: str):
    if image is None:
        return "Please upload an image."
    if not question.strip():
        return "Please enter a question."

    conversation = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image.convert("RGB")},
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
        generated = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].shape[-1]
    return processor.batch_decode(
        generated[:, prompt_len:], skip_special_tokens=True
    )[0].strip()

demo = gr.Interface(
    fn=answer,
    inputs=[
        gr.Image(type="pil", label="Upload image"),
        gr.Textbox(
            label="Question",
            placeholder="What is shown in this image?",
        ),
    ],
    outputs=gr.Textbox(label="VLM answer"),
    title="LoRA-Fine-Tuned SmolVLM",
    description="Vision-language question answering using a LoRA adapter.",
)

if __name__ == "__main__":
    demo.launch()
