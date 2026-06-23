# Krea 2 LoRA Trainer

A working, isolated LoRA trainer for **Krea 2 RAW/Base**. Train on RAW/Base, run the trained LoRA on Krea 2 Turbo.

> Status: experimental but proven locally. The current CLI path successfully trained a character LoRA on an RTX 3090 and generated Turbo samples from the checkpoints.

## What this repo does

- Loads Krea 2 RAW/Base `.safetensors` using the official minimal Krea OSS model code vendored under `vendor/krea2_oss/`.
- Injects LoRA modules into the main Krea 2 DiT attention layers.
- Caches Qwen Image VAE latents and Qwen3-VL text embeddings.
- Trains LoRA weights only.
- Supports 24GB GPUs by storing frozen base linear weights as FP8 while keeping LoRA weights trainable in fp32.
- Saves `.safetensors` LoRA checkpoints.
- Includes a minimal Gradio UI wrapper around the proven CLI path.

## Important disclaimer

This repository does **not** include Krea 2 model weights. You must download and use the weights according to Krea's license:

- Krea 2 licensing: <https://www.krea.ai/krea-2-licensing>
- Official Krea 2 OSS / RAW and Turbo checkpoints are subject to Krea's terms.

The trainer code is MIT licensed. Vendored Krea OSS reference code remains attributable to its upstream authors.

## Requirements

- Linux + NVIDIA CUDA GPU recommended.
- Tested locally on RTX 3090 24GB.
- Python environment compatible with Krea 2 OSS dependencies.
- Krea 2 RAW/Base checkpoint path, downloaded automatically from HuggingFace if missing.
  Configure in `config.yaml`:

```yaml
model:
  raw_checkpoint: models/raw.safetensors  # local path (auto-created on download)
  hf_repo: AlperKTS/krea2-lora-trainer-assets
  hf_filename: raw.safetensors
```

The original local experiment used the Krea OSS environment here:

```bash
/home/alper/Downloads/watering-hole/.venv/bin/python
```

For a fresh env, use `uv`:

```bash
uv sync
```

## Dataset format

Each image can have a matching `.txt` caption:

```text
dataset/
  001.png
  001.txt
  002.webp
  002.txt
```

Example caption:

```text
a portrait photo of yelizk2 woman, realistic character, detailed face
```

Create simple captions for a folder:

```bash
python scripts/make_captions.py \
  --dataset /path/to/dataset \
  --trigger yelizk2
```

## Train from CLI

Edit:

```text
configs/yeliz_krea2_lora.yaml
```

Then run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_krea2_lora.py --config configs/yeliz_krea2_lora.yaml
```

Outputs are written under the config's `train.output_dir`.

## RTX 3090-safe defaults

The verified 24GB path uses:

```yaml
dataset:
  resolution: 512

lora:
  rank: 16
  alpha: 16
  target_modules:
    - attn.wq
    - attn.wk
    - attn.wv
    - attn.wo

train:
  batch_size: 1
  gradient_accumulation_steps: 1
  fp8_base: true
  gradient_checkpointing: true
```

## Resume training

Optimizer state is not saved yet, but LoRA weights can be loaded and continued.
Use a slightly lower LR when continuing if the LoRA is already strong.

```yaml
train:
  resume_lora: /path/to/krea2_lora_step001500.safetensors
  resume_step: 1500
  steps: 2500
  learning_rate: 0.00003
```

Then run the same CLI command. The progress bar starts from `resume_step`, and new checkpoint names continue from that step count.

## Generate comparison samples

After training, compare all checkpoints in a folder:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python sample_lora_grid.py \
  --lora-dir /path/to/output_dir \
  --out-dir /path/to/sample_dir \
  --prompt 'a portrait photo of yelizk2 woman, realistic character, detailed face, soft studio lighting' \
  --width 512 --height 512 --steps 8 --seed 12345 --strength 1.0
```

This produces:

```text
baseline.png
step0250.png
step0500.png
...
comparison_sheet.png
```

## Launch UI

Install UI dependency if needed:

```bash
pip install gradio
```

Run:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:7860
```

The UI writes a config and launches `train_krea2_lora.py` as a subprocess, preserving the tested CLI path.

## Current limitations

- Optimizer state is not checkpointed yet.
- ComfyUI native LoRA key compatibility still needs a dedicated converter/load test.
- The UI is intentionally minimal; a richer dashboard with preview generation is the next milestone.
- Training at 768+ resolution may require more than 24GB or further memory work.

## Roadmap

- [x] Working Krea 2 RAW/Base LoRA training loop.
- [x] FP8 frozen-base memory path for RTX 3090.
- [x] Checkpoint sampling grid against Turbo.
- [x] Basic resume-from-LoRA weights.
- [x] Minimal Gradio UI wrapper.
- [x] Auto-download RAW/Base checkpoint from HuggingFace if missing.
- [ ] Save optimizer/scheduler state for true resume.
- [ ] ComfyUI LoRA converter / loader compatibility.
- [ ] Dataset captioning and image preview UI.
- [ ] One-click train + sample pipeline.
- [ ] Packaging and release artifacts.
