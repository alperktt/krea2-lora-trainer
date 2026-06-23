# Krea 2 LoRA Trainer

A working, isolated LoRA trainer for **Krea 2 RAW/Base**. Train LoRAs on RAW/Base, then apply the trained LoRA on Krea 2 Turbo.

> Status: experimental but proven locally. The current CLI path successfully trained a LoRA on an RTX 3090 and generated Turbo samples from checkpoints.

## What can be trained?

This is **not only a character trainer**. It is a general Krea 2 LoRA trainer. You can train concepts such as:

- people / identity
- fictional characters
- art styles
- objects
- products
- clothing
- materials
- poses / visual motifs
- brand-safe internal concepts

The difference is mostly in your dataset and captions. Use a unique trigger word for the concept, for example:

```text
k2trigger
```

Caption examples:

```text
a portrait photo of k2trigger person, realistic lighting
an illustration in k2trigger style, vibrant colors, expressive brushwork
a product photo of k2trigger backpack, white studio background
a macro photo of k2trigger material texture
```

## What this repo does

- Loads Krea 2 RAW/Base `.safetensors` using the official minimal Krea OSS model code vendored under `vendor/krea2_oss/`.
- Injects LoRA modules into the main Krea 2 DiT attention layers.
- Caches Qwen Image VAE latents and Qwen3-VL text embeddings.
- Trains **transformer/model LoRA weights only** by default.
- Keeps the text encoder frozen by default.
- Supports 24GB GPUs by storing frozen base linear weights as FP8 while keeping LoRA weights trainable in fp32.
- Saves `.safetensors` LoRA checkpoints.
- Includes a minimal Gradio UI wrapper around the proven CLI path.

## Important: what is trained?

Current implementation trains LoRA adapters on the **Krea 2 MMDiT / transformer attention layers**:

```yaml
lora:
  target_modules:
    - attn.wq
    - attn.wk
    - attn.wv
    - attn.wo
```

The following are frozen:

- Qwen3-VL text encoder
- Qwen Image VAE
- original Krea 2 base weights

So yes: the successful local experiment trained **model/transformer LoRA**, not text encoder LoRA. This is the safest first path and is what most image LoRA training setups do. Text encoder LoRA can be added later, but it costs more VRAM, complicates saving/loading, and is usually not needed for a first working Krea 2 LoRA trainer.

## Important disclaimer

This repository does **not** include Krea 2 model weights. The trainer can automatically download the training asset from a separate Hugging Face repo if configured.

Krea 2 licensing:

- <https://www.krea.ai/krea-2-licensing>

The trainer code is MIT licensed. Vendored Krea OSS reference code remains attributable to its upstream authors. The Krea 2 weights remain governed by Krea's terms.

## Requirements

- Linux + NVIDIA CUDA GPU recommended.
- Tested locally on RTX 3090 24GB.
- Python environment compatible with Krea 2 OSS dependencies.
- Krea 2 RAW/Base checkpoint, downloaded automatically from Hugging Face if missing.

Example config:

```yaml
model:
  raw_checkpoint: models/raw.safetensors  # local path; auto-created on download
  hf_repo: AlperKTS/krea2-lora-trainer-assets
  hf_filename: raw.safetensors
```

For a fresh env, use `uv`:

```bash
uv sync
```

Or install requirements manually in your own venv:

```bash
pip install -r requirements.txt
```

## Dataset format

Each image can have a matching `.txt` caption:

```text
data/my-concept/
  001.png
  001.txt
  002.webp
  002.txt
```

Create simple captions for a folder:

```bash
python scripts/make_captions.py \
  --dataset data/my-concept \
  --trigger k2trigger \
  --concept "person"
```

For style training:

```bash
python scripts/make_captions.py \
  --dataset data/my-style \
  --trigger k2style \
  --concept "style" \
  --caption "an image in {trigger} {concept}"
```

## Train from CLI

Copy and edit the generic config:

```bash
cp configs/example.yaml configs/my-concept.yaml
```

Then run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_krea2_lora.py --config configs/my-concept.yaml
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

## Suggested starting points

Identity / character:

```yaml
steps: 1200-2500
rank: 16
learning_rate: 0.00003-0.00005
```

Style:

```yaml
steps: 2000-4000
rank: 16-32
learning_rate: 0.00005-0.0001
```

Object / product:

```yaml
steps: 1200-3000
rank: 16
learning_rate: 0.00003-0.00007
```

These are starting points, not rules. Dataset quality matters more than exact step count.

## Resume training

Optimizer state is not saved yet, but LoRA weights can be loaded and continued. Use a slightly lower LR when continuing if the LoRA is already strong.

```yaml
train:
  resume_lora: outputs/my-concept/krea2_lora_step001500.safetensors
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
  --turbo models/turbo.safetensors \
  --lora-dir outputs/my-concept \
  --out-dir outputs/my-concept-samples \
  --prompt 'a high quality image of k2trigger subject, studio lighting, detailed' \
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
- Text encoder LoRA training is not implemented yet; text encoder is frozen.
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
- [ ] Optional text encoder LoRA training.
- [ ] ComfyUI LoRA converter / loader compatibility.
- [ ] Dataset captioning and image preview UI.
- [ ] One-click train + sample pipeline.
- [ ] Packaging and release artifacts.
