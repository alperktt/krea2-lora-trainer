#!/usr/bin/env python3
"""Generate comparable Krea 2 Turbo samples for baseline + LoRA checkpoints.

This avoids ComfyUI for now: it uses the same isolated Krea OSS vendor code and
our FP8 frozen-base wrapper so the 26GB Turbo checkpoint can run on a 24GB 3090.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from einops import rearrange
from PIL import Image, ImageDraw
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
KREA_VENDOR = ROOT / "vendor" / "krea2_oss"
sys.path.insert(0, str(KREA_VENDOR))

import train_krea2_lora as tr  # noqa: E402
from autoencoder import QwenAutoencoder  # noqa: E402
from encoder import Qwen3VLConditioner, TextEncoderConfig  # noqa: E402
from sampling import prepare, timesteps  # noqa: E402


def encode_text(prompt: str, dtype: torch.dtype, device: str):
    print("[text] loading Qwen3VL encoder")
    te_cfg = TextEncoderConfig(model_id="Qwen/Qwen3-VL-4B-Instruct")
    encoder = Qwen3VLConditioner(te_cfg.model_id, te_cfg.max_length, select_layers=te_cfg.select_layers)
    encoder = encoder.to(device=device, dtype=dtype).eval().requires_grad_(False)
    with torch.no_grad():
        txt, txtmask = encoder([prompt])
    txt = txt.detach().cpu()
    txtmask = txtmask.detach().cpu()
    del encoder
    gc.collect(); torch.cuda.empty_cache()
    return txt, txtmask


def load_lora_into_model(model, lora_path: Path, strength: float):
    # Inject the same attention LoRA modules used in training.
    replaced = tr.inject_lora(
        model,
        ["attn.wq", "attn.wk", "attn.wv", "attn.wo"],
        rank=16,
        alpha=16,
        dropout=0.0,
        include_text_fusion=False,
    )
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name, module in tr.iter_lora_modules(model):
            down_key = f"{name}.lora_down.weight"
            up_key = f"{name}.lora_up.weight"
            alpha_key = f"{name}.alpha"
            if down_key not in keys or up_key not in keys:
                raise KeyError(f"LoRA {lora_path} missing keys for {name}")
            module.lora_down.weight.data.copy_(f.get_tensor(down_key).to(device=module.lora_down.weight.device, dtype=module.lora_down.weight.dtype))
            module.lora_up.weight.data.copy_(f.get_tensor(up_key).to(device=module.lora_up.weight.device, dtype=module.lora_up.weight.dtype))
            alpha = float(f.get_tensor(alpha_key).item()) if alpha_key in keys else float(module.alpha)
            module.alpha = alpha
            module.scale = (alpha / module.rank) * float(strength)
            module.requires_grad_(False)
    print(f"[lora] loaded {lora_path.name} into {len(replaced)} modules at strength {strength}")


@torch.no_grad()
def generate_latent(model, txt, txtmask, *, width: int, height: int, steps: int, seed: int, dtype: torch.dtype, device: str):
    # Turbo: cfg disabled, mu fixed 1.15.
    patch = model.config.patch
    compression = 8
    channels = 16
    align = compression * patch
    width = ((width + align - 1) // align) * align
    height = ((height + align - 1) // align) * align
    noise = torch.randn(
        1, channels, height // compression, width // compression,
        device=device, dtype=dtype,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    txt = txt.to(device=device, dtype=dtype)
    txtmask = txtmask.to(device=device, dtype=torch.bool)
    img, pos, mask = prepare(noise, txt.shape[1], patch, txtmask)
    x1 = (256 // (compression * patch)) ** 2
    x2 = (1280 // (compression * patch)) ** 2
    ts = timesteps(img.shape[1], steps, x1, x2, mu=1.15)
    latent_tokens = img
    for i, (tcurr, tprev) in enumerate(zip(ts[:-1], ts[1:]), 1):
        print(f"    step {i}/{steps}")
        t = torch.full((1,), tcurr, dtype=latent_tokens.dtype, device=device)
        v = model(img=latent_tokens, context=txt, t=t, pos=pos, mask=mask)
        latent_tokens = latent_tokens + (tprev - tcurr) * v
    latent = rearrange(
        latent_tokens,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        ph=patch, pw=patch,
        h=height // (compression * patch),
        w=width // (compression * patch),
    )
    return latent.detach().cpu()


@torch.no_grad()
def decode_latents(latents: list[tuple[str, torch.Tensor]], out_dir: Path, dtype: torch.dtype, device: str):
    print("[decode] loading Qwen VAE")
    ae = QwenAutoencoder().to(device=device, dtype=dtype).eval().requires_grad_(False)
    paths = []
    for label, latent in latents:
        x = latent.to(device=device, dtype=dtype)
        img = ae.decode(x.to(torch.bfloat16))
        img = img.clamp(-1, 1) * 0.5 + 0.5
        arr = rearrange(img * 255.0, "b c h w -> b h w c").cpu().byte().numpy()[0]
        path = out_dir / f"{label}.png"
        Image.fromarray(arr).save(path)
        print(f"[save] {path}")
        paths.append(path)
    del ae
    gc.collect(); torch.cuda.empty_cache()
    return paths


def make_contact_sheet(paths: list[Path], out_path: Path):
    images = [Image.open(p).convert("RGB") for p in paths]
    labels = [p.stem for p in paths]
    w, h = images[0].size
    pad = 16
    label_h = 34
    cols = min(3, len(images))
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + label_h) + (rows + 1) * pad), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (img, label) in enumerate(zip(images, labels)):
        r, c = divmod(i, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + label_h + pad)
        draw.text((x, y), label, fill="black")
        sheet.paste(img, (x, y + label_h))
    sheet.save(out_path)
    print(f"[sheet] {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turbo", default="/home/alper/Downloads/watering-hole/turbo.safetensors")
    ap.add_argument("--lora-dir", default="/home/alper/Desktop/train/krea2-lora-trainer/outputs/yelizk2_quick_200")
    ap.add_argument("--out-dir", default="/home/alper/Desktop/train/krea2-lora-trainer/outputs/yelizk2_quick_200_samples")
    ap.add_argument("--prompt", default="a portrait photo of yelizk2 woman, realistic character, detailed face, soft studio lighting")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()

    device = "cuda"
    dtype = torch.bfloat16
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = Path(args.lora_dir)
    step_files = sorted(lora_dir.glob("krea2_lora_step*.safetensors"))
    loras = []
    for p in step_files:
        # krea2_lora_step001250.safetensors -> step1250
        num = p.stem.split("step")[-1]
        loras.append((f"step{int(num):04d}", p))
    final_path = lora_dir / "krea2_lora_final.safetensors"
    if final_path.exists():
        loras.append(("final", final_path))
    if not loras:
        raise FileNotFoundError(f"No krea2_lora_step*.safetensors files in {lora_dir}")
    print("[loras]", ", ".join(label for label, _ in loras))

    (out_dir / "prompt.txt").write_text(args.prompt + "\n", encoding="utf-8")
    txt, txtmask = encode_text(args.prompt, dtype=dtype, device=device)

    latents: list[tuple[str, torch.Tensor]] = []
    jobs: list[tuple[str, Path | None]] = [("baseline", None)] + loras
    for label, lora_path in jobs:
        print(f"[model] loading Turbo for {label}")
        model = tr.load_mmdit(args.turbo, dtype=dtype, device=device, fp8_base=True).eval().requires_grad_(False)
        model.gradient_checkpointing = False
        if lora_path is not None:
            load_lora_into_model(model, lora_path, args.strength)
        latent = generate_latent(model, txt, txtmask, width=args.width, height=args.height, steps=args.steps, seed=args.seed, dtype=dtype, device=device)
        latents.append((label, latent))
        del model
        gc.collect(); torch.cuda.empty_cache()

    paths = decode_latents(latents, out_dir=out_dir, dtype=dtype, device=device)
    make_contact_sheet(paths, out_dir / "comparison_sheet.png")
    print(json.dumps({"out_dir": str(out_dir), "images": [str(p) for p in paths], "sheet": str(out_dir / "comparison_sheet.png")}, indent=2))


if __name__ == "__main__":
    main()
