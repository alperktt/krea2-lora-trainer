#!/usr/bin/env python3
"""Minimal Krea 2 RAW LoRA trainer.

This trainer intentionally uses Krea's official minimal OSS model code copied under
vendor/krea2_oss and keeps the user's ComfyUI install untouched.

It trains LoRA adapters on the RAW/Base checkpoint and saves safetensors with both
plain Krea key names and metadata useful for later ComfyUI conversion if needed.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from einops import rearrange
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

DEFAULT_TRAINING_ASSET_REPO = "AlperKTS/krea2-lora-trainer-assets"
DEFAULT_RAW_FILENAME = "raw.safetensors"

ROOT = Path(__file__).resolve().parent
KREA_VENDOR = ROOT / "vendor" / "krea2_oss"
sys.path.insert(0, str(KREA_VENDOR))

from autoencoder import QwenAutoencoder  # noqa: E402
from encoder import Qwen3VLConditioner, TextEncoderConfig  # noqa: E402
from mmdit import SingleMMDiTConfig, SingleStreamDiT  # noqa: E402
from sampling import prepare  # noqa: E402

KREA2_CONFIG = SingleMMDiTConfig(
    features=6144,
    tdim=256,
    txtdim=2560,
    heads=48,
    kvheads=12,
    multiplier=4,
    layers=28,
    patch=2,
    channels=16,
    txtheads=20,
    txtkvheads=20,
    txtlayers=12,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def dtype_from_name(name: str) -> torch.dtype:
    name = str(name).lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unknown dtype: {name}")


class ImageCaptionDataset(Dataset):
    def __init__(self, path: str | Path, caption_ext: str, default_caption: str, resolution: int, center_crop: bool = True):
        self.root = Path(path)
        self.caption_ext = caption_ext
        self.default_caption = default_caption
        self.resolution = int(resolution)
        self.center_crop = bool(center_crop)
        self.items = []
        for p in sorted(self.root.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                cap = p.with_suffix(caption_ext)
                self.items.append((p, cap))
        if not self.items:
            raise FileNotFoundError(f"No images found in {self.root}")

    def __len__(self):
        return len(self.items)

    def _load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        img = ImageOps.exif_transpose(img)
        if self.center_crop:
            w, h = img.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            img = img.crop((left, top, left + side, top + side))
        img = img.resize((self.resolution, self.resolution), Image.Resampling.LANCZOS)
        arr = torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
        arr = arr.view(self.resolution, self.resolution, 3).permute(2, 0, 1).float()
        return arr / 127.5 - 1.0

    def __getitem__(self, idx: int):
        image_path, caption_path = self.items[idx]
        if caption_path.exists():
            caption = caption_path.read_text(encoding="utf-8").strip()
        else:
            caption = self.default_caption
        return {"image": self._load_image(image_path), "caption": caption, "image_path": str(image_path)}


def collate(batch):
    return {
        "image": torch.stack([x["image"] for x in batch], dim=0),
        "caption": [x["caption"] for x in batch],
        "image_path": [x["image_path"] for x in batch],
    }


class FrozenLinear(nn.Module):
    """Frozen Linear that may store its base weight in FP8 and dequantize per forward.

    Krea 2 RAW BF16 is slightly larger than a 24GB RTX 3090. Storing all large base
    matrices as float8_e4m3fn makes LoRA training feasible without touching the
    trainable LoRA weights, which stay float32.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, *, fp8_base: bool, compute_dtype: torch.dtype, device: str):
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        w_dtype = torch.float8_e4m3fn if fp8_base and weight.ndim == 2 and weight.numel() > 1024 else compute_dtype
        self.weight = nn.Parameter(weight.detach().to(device=device, dtype=w_dtype).contiguous(), requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias.detach().to(device=device, dtype=compute_dtype).contiguous(), requires_grad=False)
        self.fp8_base = self.weight.dtype == torch.float8_e4m3fn

    def forward(self, x):
        # F.linear requires matching dtypes. Dequantizing one layer at a time costs
        # temporary VRAM but avoids storing the whole 12.9B model in BF16.
        return F.linear(x, self.weight.to(dtype=x.dtype), None if self.bias is None else self.bias.to(dtype=x.dtype))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        self.lora_down = nn.Linear(base.in_features, self.rank, bias=False, dtype=torch.float32)
        self.lora_up = nn.Linear(self.rank, base.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.base.requires_grad_(False)

    def forward(self, x):
        out = self.base(x)
        lora = self.lora_up(self.lora_down(self.dropout(x.float()))) * self.scale
        return out + lora.to(dtype=out.dtype)


def _get_parent(root: nn.Module, dotted: str):
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def move_and_quantize_for_lora(model: nn.Module, *, device: str, compute_dtype: torch.dtype, fp8_base: bool = True):
    """Move model to GPU without materializing all Linear weights as BF16.

    Must be called while the assigned checkpoint tensors are still on CPU. It walks
    the module tree, replaces every nn.Linear with FrozenLinear, then moves the
    remaining direct parameters/buffers to GPU.
    """
    for child_name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            frozen = FrozenLinear(child.weight, child.bias, fp8_base=fp8_base, compute_dtype=compute_dtype, device=device)
            setattr(model, child_name, frozen)
        else:
            move_and_quantize_for_lora(child, device=device, compute_dtype=compute_dtype, fp8_base=fp8_base)
    # Move parameters/buffers owned directly by this module (not children).
    for pname, p in list(model.named_parameters(recurse=False)):
        new_p = nn.Parameter(p.detach().to(device=device, dtype=compute_dtype if p.is_floating_point() else p.dtype).contiguous(), requires_grad=False)
        setattr(model, pname, new_p)
    for bname, b in list(model.named_buffers(recurse=False)):
        setattr(model, bname, b.detach().to(device=device, dtype=compute_dtype if b.is_floating_point() else b.dtype).contiguous())


def inject_lora(model: nn.Module, target_suffixes: Iterable[str], rank: int, alpha: float, dropout: float, include_text_fusion: bool = False) -> list[str]:
    target_suffixes = tuple(target_suffixes)
    replaced = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, (nn.Linear, FrozenLinear)):
            continue
        if not include_text_fusion and not name.startswith("blocks."):
            continue
        if not any(name.endswith(sfx) for sfx in target_suffixes):
            continue
        parent, child = _get_parent(model, name)
        lora = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        # LoRA trainable weights stay float32 but must live on the same device as base.
        lora.lora_down.to(device=module.weight.device)
        lora.lora_up.to(device=module.weight.device)
        setattr(parent, child, lora)
        replaced.append(name)
    if not replaced:
        raise RuntimeError(f"No Linear modules matched target suffixes: {target_suffixes}")
    return replaced


def iter_lora_modules(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def lora_parameters(model: nn.Module):
    for _, module in iter_lora_modules(model):
        yield from module.lora_down.parameters()
        yield from module.lora_up.parameters()


def save_lora(model: nn.Module, path: str | Path, metadata_extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {}
    modules = []
    for name, module in iter_lora_modules(model):
        modules.append(name)
        # Plain Krea OSS keys: blocks.0.attn.wq.lora_down.weight
        tensors[f"{name}.lora_down.weight"] = module.lora_down.weight.detach().cpu().contiguous()
        tensors[f"{name}.lora_up.weight"] = module.lora_up.weight.detach().cpu().contiguous()
        tensors[f"{name}.alpha"] = torch.tensor(float(module.alpha), dtype=torch.float32)
        # Extra Comfy-like prefix; harmless duplication and useful for conversion scripts.
        tensors[f"diffusion_model.{name}.lora_down.weight"] = tensors[f"{name}.lora_down.weight"].clone()
        tensors[f"diffusion_model.{name}.lora_up.weight"] = tensors[f"{name}.lora_up.weight"].clone()
        tensors[f"diffusion_model.{name}.alpha"] = tensors[f"{name}.alpha"].clone()
    metadata = {
        "format": "krea2-oss-lora",
        "base_model": "Krea 2 RAW/Base",
        "rank_modules": json.dumps(modules),
        "note": "Train on RAW/Base, apply on Krea 2 Turbo. If ComfyUI cannot load directly, convert keys from this plain Krea format.",
    }
    if metadata_extra:
        metadata.update({k: str(v) for k, v in metadata_extra.items()})
    save_file(tensors, str(path), metadata=metadata)


def load_lora_weights(model: nn.Module, path: str | Path, *, strength: float = 1.0) -> int:
    """Load a previously saved Krea2 LoRA into already-injected LoRA modules.

    This is used for resume training and for sampling. Optimizer state is not
    restored; for continuation, resume with a slightly lower LR if needed.
    """
    path = Path(path)
    loaded = 0
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name, module in iter_lora_modules(model):
            down_key = f"{name}.lora_down.weight"
            up_key = f"{name}.lora_up.weight"
            alpha_key = f"{name}.alpha"
            if down_key not in keys or up_key not in keys:
                # Prefer plain keys but tolerate diffusion_model-prefixed keys.
                down_key = f"diffusion_model.{name}.lora_down.weight"
                up_key = f"diffusion_model.{name}.lora_up.weight"
                alpha_key = f"diffusion_model.{name}.alpha"
            if down_key not in keys or up_key not in keys:
                continue
            module.lora_down.weight.data.copy_(f.get_tensor(down_key).to(device=module.lora_down.weight.device, dtype=module.lora_down.weight.dtype))
            module.lora_up.weight.data.copy_(f.get_tensor(up_key).to(device=module.lora_up.weight.device, dtype=module.lora_up.weight.dtype))
            alpha = float(f.get_tensor(alpha_key).item()) if alpha_key in keys else float(module.alpha)
            module.alpha = alpha
            module.scale = (alpha / module.rank) * float(strength)
            loaded += 1
    if loaded == 0:
        raise RuntimeError(f"No matching LoRA weights loaded from {path}")
    return loaded


def load_mmdit(raw_checkpoint: str | Path, dtype: torch.dtype, device: str = "cuda", fp8_base: bool = True) -> SingleStreamDiT:
    with torch.device("meta"):
        model = SingleStreamDiT(KREA2_CONFIG)
    state = load_file(str(raw_checkpoint), device="cpu")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    # Do NOT call model.to(cuda,bf16): the RAW checkpoint is too large for 24GB.
    move_and_quantize_for_lora(model, device=device, compute_dtype=dtype, fp8_base=fp8_base)
    model.train()
    return model


def encode_images(ae: QwenAutoencoder, images: torch.Tensor, dtype: torch.dtype, device: str) -> torch.Tensor:
    images = images.to(device=device, dtype=dtype)
    # Qwen Image VAE is 3D: B,C,F,H,W. Use F=1 for images.
    video = rearrange(images, "b c h w -> b c 1 h w")
    posterior = ae.ae.encode(video).latent_dist
    latents = posterior.sample()
    latents = (latents - ae.latents_mean.to(latents.device, latents.dtype)) / ae.latents_std.to(latents.device, latents.dtype)
    return rearrange(latents, "b c 1 h w -> b c h w")


@torch.no_grad()
def build_cache(cfg: dict, ds: ImageCaptionDataset, dtype: torch.dtype, device: str):
    cache_dir = Path(cfg["train"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"cache_res{cfg['dataset']['resolution']}_{len(ds)}.pt"
    if cache_file.exists():
        print(f"[cache] using {cache_file}")
        return torch.load(cache_file, map_location="cpu")

    print("[cache] loading VAE + Qwen3VL text encoder")
    ae = QwenAutoencoder().to(device=device, dtype=dtype).eval().requires_grad_(False)
    te_cfg = TextEncoderConfig(model_id="Qwen/Qwen3-VL-4B-Instruct")
    encoder = Qwen3VLConditioner(te_cfg.model_id, te_cfg.max_length, select_layers=te_cfg.select_layers)
    encoder = encoder.to(device=device, dtype=dtype).eval().requires_grad_(False)

    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    records = []
    for batch in tqdm(loader, desc="cache latents/text"):
        latents = encode_images(ae, batch["image"], dtype=dtype, device=device).cpu()
        txt, txtmask = encoder(batch["caption"])
        records.append({
            "latent": latents.cpu(),
            "txt": txt.cpu(),
            "txtmask": txtmask.cpu(),
            "caption": batch["caption"][0],
            "image_path": batch["image_path"][0],
        })
    payload = {"records": records, "resolution": cfg["dataset"]["resolution"], "caption_ext": cfg["dataset"]["caption_ext"]}
    torch.save(payload, cache_file)
    print(f"[cache] wrote {cache_file}")
    del ae, encoder
    gc.collect(); torch.cuda.empty_cache()
    return payload


class CachedDataset(Dataset):
    def __init__(self, payload):
        self.records = payload["records"]
    def __len__(self):
        return len(self.records)
    def __getitem__(self, idx):
        return self.records[idx]


def cached_collate(batch):
    return {
        "latent": torch.cat([x["latent"] for x in batch], dim=0),
        "txt": torch.cat([x["txt"] for x in batch], dim=0),
        "txtmask": torch.cat([x["txtmask"] for x in batch], dim=0),
        "caption": [x["caption"] for x in batch],
        "image_path": [x["image_path"] for x in batch],
    }


def make_optimizer(name: str, params, lr: float, weight_decay: float):
    name = str(name).lower()
    if name == "adamw8bit":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            print(f"[warn] bitsandbytes AdamW8bit unavailable ({e}); falling back to torch AdamW")
    if name in {"adamw", "adamw8bit"}:
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


def resolve_checkpoint(cfg: dict) -> str:
    """Return local RAW checkpoint path, downloading from HF if configured/missing."""
    model_cfg = cfg.get("model", {})
    raw_checkpoint = Path(str(model_cfg.get("raw_checkpoint", "models/raw.safetensors"))).expanduser()
    if not raw_checkpoint.is_absolute():
        raw_checkpoint = ROOT / raw_checkpoint
    if raw_checkpoint.exists():
        return str(raw_checkpoint)

    repo = model_cfg.get("hf_repo", DEFAULT_TRAINING_ASSET_REPO)
    filename = model_cfg.get("hf_filename", DEFAULT_RAW_FILENAME)
    print(f"[download] RAW checkpoint not found at {raw_checkpoint}")
    print(f"[download] downloading {repo}/{filename}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise RuntimeError("huggingface_hub is required for auto-download. Install it or set model.raw_checkpoint to an existing file.") from e
    raw_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    downloaded = Path(hf_hub_download(repo_id=repo, filename=filename, local_dir=str(raw_checkpoint.parent), local_dir_use_symlinks=False))
    if downloaded.resolve() != raw_checkpoint.resolve():
        raw_checkpoint.write_bytes(downloaded.read_bytes())
    return str(raw_checkpoint)


def train(cfg: dict, dry_run: bool = False, inspect_only: bool = False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this trainer")
    device = "cuda"
    dtype = dtype_from_name(cfg["model"].get("dtype", "bf16"))
    seed = int(cfg["train"].get("seed", 42))
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    ds = ImageCaptionDataset(
        cfg["dataset"]["path"], cfg["dataset"].get("caption_ext", ".txt"),
        cfg["dataset"].get("default_caption", "a photo"), int(cfg["dataset"].get("resolution", 768)),
        bool(cfg["dataset"].get("center_crop", True)),
    )
    print(f"[data] {len(ds)} images from {cfg['dataset']['path']}")
    if inspect_only:
        for p, cap in ds.items:
            print(f"  {p.name} :: {cap.read_text().strip() if cap.exists() else cfg['dataset'].get('default_caption')}")
        return

    cache = build_cache(cfg, ds, dtype=dtype, device=device)
    loader = DataLoader(CachedDataset(cache), batch_size=int(cfg["train"].get("batch_size", 1)), shuffle=True, collate_fn=cached_collate)

    print("[model] loading Krea 2 RAW/Base MMDiT")
    raw_checkpoint = resolve_checkpoint(cfg)
    model = load_mmdit(raw_checkpoint, dtype=dtype, device=device, fp8_base=bool(cfg["train"].get("fp8_base", True)))
    model.gradient_checkpointing = bool(cfg["train"].get("gradient_checkpointing", True))
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = inject_lora(
        model,
        cfg["lora"]["target_modules"],
        int(cfg["lora"]["rank"]),
        float(cfg["lora"].get("alpha", cfg["lora"]["rank"])),
        float(cfg["lora"].get("dropout", 0.0)),
        include_text_fusion=bool(cfg["lora"].get("include_text_fusion", False)),
    )
    print(f"[lora] injected {len(replaced)} modules")
    print("[lora] first modules:", ", ".join(replaced[:8]), "..." if len(replaced) > 8 else "")
    resume_lora = cfg["train"].get("resume_lora")
    if resume_lora:
        loaded = load_lora_weights(model, resume_lora, strength=float(cfg["train"].get("resume_strength", 1.0)))
        print(f"[resume] loaded {loaded} LoRA modules from {resume_lora}")
    if dry_run:
        out = Path(cfg["train"]["output_dir"]) / "dry_run_lora.safetensors"
        save_lora(model, out, {"dry_run": True, "targets": cfg["lora"]["target_modules"]})
        print(f"[dry-run] saved {out}")
        return

    params = list(lora_parameters(model))
    total_trainable = sum(p.numel() for p in params)
    print(f"[train] trainable LoRA params: {total_trainable:,}")
    opt = make_optimizer(cfg["train"].get("optimizer", "adamw8bit"), params, float(cfg["train"].get("learning_rate", 5e-5)), float(cfg["train"].get("weight_decay", 0.0)))

    out_dir = Path(cfg["train"]["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    steps = int(cfg["train"].get("steps", 1000))
    grad_accum = int(cfg["train"].get("gradient_accumulation_steps", 1))
    save_every = int(cfg["train"].get("save_every", 200))
    log_every = int(cfg["train"].get("log_every", 10))
    min_t = float(cfg["train"].get("min_timestep", 0.001)); max_t = float(cfg["train"].get("max_timestep", 1.0))
    patch = model.config.patch

    global_step = int(cfg["train"].get("resume_step", 0) or 0)
    accum = 0
    running = 0.0
    opt.zero_grad(set_to_none=True)
    pbar = tqdm(total=steps, initial=global_step, desc="train")
    while global_step < steps:
        for batch in loader:
            latent = batch["latent"].to(device=device, dtype=dtype, non_blocking=True)
            txt = batch["txt"].to(device=device, dtype=dtype, non_blocking=True)
            txtmask = batch["txtmask"].to(device=device, dtype=torch.bool, non_blocking=True)
            noise = torch.randn_like(latent)
            b = latent.shape[0]
            t = torch.rand((b,), device=device, dtype=dtype) * (max_t - min_t) + min_t
            view_t = t.view(b, 1, 1, 1)
            noisy = (1.0 - view_t) * latent + view_t * noise
            target_latent = noise - latent
            img_tokens, pos, mask = prepare(noisy, txt.shape[1], patch, txtmask)
            target_tokens = rearrange(target_latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
            pred = model(img=img_tokens, context=txt, t=t, pos=pos, mask=mask)
            loss = F.mse_loss(pred.float(), target_tokens.float()) / grad_accum
            loss.backward()
            running += float(loss.detach().cpu()) * grad_accum
            accum += 1
            if accum % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                global_step += 1
                pbar.update(1)
                if global_step % log_every == 0:
                    avg = running / log_every
                    pbar.set_postfix(loss=f"{avg:.5f}")
                    running = 0.0
                if global_step % save_every == 0:
                    ckpt = out_dir / f"krea2_lora_step{global_step:06d}.safetensors"
                    save_lora(model, ckpt, {"step": global_step, "trigger_word": cfg["dataset"].get("trigger_word", "")})
                    print(f"\n[save] {ckpt}")
                if global_step >= steps:
                    break
    pbar.close()
    final = out_dir / "krea2_lora_final.safetensors"
    save_lora(model, final, {"step": global_step, "trigger_word": cfg["dataset"].get("trigger_word", "")})
    print(f"[done] saved {final}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="load/cache/inject LoRA and save a tiny adapter, but do not train")
    ap.add_argument("--inspect-data", action="store_true", help="show dataset/captions and exit before loading models")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    train(cfg, dry_run=args.dry_run, inspect_only=args.inspect_data)


if __name__ == "__main__":
    main()
