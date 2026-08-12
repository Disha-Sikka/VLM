# LoRA Fine-Tuning of SmolVLM for Visual Question Answering

A compact research-style Vision-Language Model project built for fast experimentation.

## What this project demonstrates

- Vision-Language Model (VLM) fine-tuning
- Supervised fine-tuning (SFT)
- Parameter-Efficient Fine-Tuning (PEFT)
- LoRA
- Hugging Face Transformers
- Hugging Face TRL
- PyTorch
- Streaming multimodal datasets
- Baseline/fine-tuned evaluation
- Gradio deployment

## Model

`HuggingFaceTB/SmolVLM-256M-Instruct`

SmolVLM-256M is a small image+text model suitable for experiments on limited GPU resources.

## Dataset

`HuggingFaceH4/llava-instruct-mix-vsft`

The full dataset is large, so this project intentionally streams a small subset for an overnight experiment.

## Run in Google Colab

1. Enable a GPU.
2. Install:

```bash
pip install -r requirements.txt
```

3. Train:

```bash
python train.py
```

Optional faster smoke test:

```bash
MAX_STEPS=50 python train.py
```

4. Evaluate:

```bash
python eval.py
```

5. Run the demo:

```bash
python app.py
```

## Suggested experiment

Run 50 steps first to verify everything works. Then run 100–300 steps on an L4/T4 depending on available time.

Record:

- training loss
- number of examples/steps
- LoRA rank
- learning rate
- baseline vs fine-tuned qualitative examples
- exact-match score on a small held-out sample

Do not invent a metric. Only report the score produced by `eval.py`.

## Deployment

The easiest public demo is a Hugging Face Space using Gradio.

Upload `app.py` and `requirements.txt`, and make the trained adapter available as a Hugging Face model repository. Set the Space secret/environment variable:

`ADAPTER_ID=your-username/your-smolvlm-lora`

Then the Space loads the base model plus your LoRA adapter.

## Resume wording after you have real results

**LoRA Fine-Tuning of SmolVLM for Visual Question Answering | PyTorch, HuggingFace, PEFT**

- Fine-tuned a pretrained 256M-parameter vision-language model using parameter-efficient LoRA/SFT on a curated subset of a multimodal instruction dataset.
- Compared pretrained and adapted model performance on a held-out VQA sample using exact-match evaluation and qualitative error analysis.
- Built and deployed a Gradio inference demo for image-conditioned question answering.

Replace the generic wording with your actual dataset size, training steps, evaluation score, and deployment URL.
