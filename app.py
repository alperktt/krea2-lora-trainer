#!/usr/bin/env python3
"""Tiny Gradio UI for Krea 2 LoRA Trainer.

Launch:
  python app.py

The UI intentionally shells out to train_krea2_lora.py so the proven CLI path
stays the source of truth. It writes a config file, starts training, and streams
recent log lines.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

try:
    import gradio as gr
except ImportError as e:  # pragma: no cover
    raise SystemExit("Gradio is not installed. Install with: pip install gradio") from e

ROOT = Path(__file__).resolve().parent
DEFAULT_RAW = "models/raw.safetensors"
DEFAULT_DATASET = "data/example-character"
DEFAULT_HF_REPO = "AlperKTS/krea2-lora-trainer-assets"
DEFAULT_HF_FILENAME = "raw.safetensors"
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
_proc: subprocess.Popen | None = None
_log_path: Path | None = None


def write_config(name, raw_checkpoint, dataset, trigger, caption, resolution, steps, save_every, lr, rank, alpha, resume_lora, resume_step):
    run_dir = RUNS / name
    cfg = {
        "model": {"raw_checkpoint": raw_checkpoint, "hf_repo": DEFAULT_HF_REPO, "hf_filename": DEFAULT_HF_FILENAME, "dtype": "bf16"},
        "dataset": {
            "path": dataset,
            "caption_ext": ".txt",
            "default_caption": caption or f"a portrait photo of {trigger} person, realistic character, detailed face",
            "resolution": int(resolution),
            "center_crop": True,
            "trigger_word": trigger,
        },
        "lora": {
            "rank": int(rank),
            "alpha": int(alpha),
            "dropout": 0.0,
            "include_text_fusion": False,
            "target_modules": ["attn.wq", "attn.wk", "attn.wv", "attn.wo"],
        },
        "train": {
            "output_dir": str(run_dir / "outputs"),
            "cache_dir": str(run_dir / "cache"),
            "seed": 42,
            "steps": int(steps),
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "learning_rate": float(lr),
            "optimizer": "adamw8bit",
            "weight_decay": 0.0,
            "save_every": int(save_every),
            "log_every": 10,
            "cache_latents": True,
            "cache_text": True,
            "fp8_base": True,
            "gradient_checkpointing": True,
            "min_timestep": 0.001,
            "max_timestep": 1.0,
        },
    }
    if resume_lora:
        cfg["train"]["resume_lora"] = resume_lora
        cfg["train"]["resume_step"] = int(resume_step or 0)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def start_train(name, raw_checkpoint, dataset, trigger, caption, resolution, steps, save_every, lr, rank, alpha, resume_lora, resume_step):
    global _proc, _log_path
    if _proc and _proc.poll() is None:
        return "A training job is already running. Stop it first.", tail_log()
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip() or "krea2_lora")
    cfg_path = write_config(safe_name, raw_checkpoint, dataset, trigger, caption, resolution, steps, save_every, lr, rank, alpha, resume_lora, resume_step)
    _log_path = cfg_path.parent / "train.log"
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cmd = [sys.executable, str(ROOT / "train_krea2_lora.py"), "--config", str(cfg_path)]
    log_f = _log_path.open("w", encoding="utf-8")
    _proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    return f"Started PID {_proc.pid}\nConfig: {cfg_path}\nLog: {_log_path}", tail_log()


def stop_train():
    global _proc
    if not _proc or _proc.poll() is not None:
        return "No running training process.", tail_log()
    _proc.send_signal(signal.SIGTERM)
    return f"Sent SIGTERM to PID {_proc.pid}", tail_log()


def status():
    if _proc is None:
        return "No job started in this UI session.", tail_log()
    code = _proc.poll()
    if code is None:
        return f"Running PID {_proc.pid}", tail_log()
    return f"Exited with code {code}", tail_log()


def tail_log(lines=80):
    if not _log_path or not _log_path.exists():
        return ""
    data = _log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(data[-int(lines):])


with gr.Blocks(title="Krea 2 LoRA Trainer") as demo:
    gr.Markdown("# Krea 2 LoRA Trainer\nTrain LoRAs on Krea 2 RAW/Base, apply them on Turbo. Proven local CLI path wrapped in a small UI.")
    with gr.Row():
        name = gr.Textbox(value="my-character", label="Run name")
        trigger = gr.Textbox(value="k2trigger", label="Trigger word")
    raw = gr.Textbox(value=DEFAULT_RAW, label="RAW/Base checkpoint path")
    dataset = gr.Textbox(value=DEFAULT_DATASET, label="Dataset folder")
    caption = gr.Textbox(value="a portrait photo of k2trigger person, realistic character, detailed face", label="Default caption")
    with gr.Row():
        resolution = gr.Number(value=512, precision=0, label="Resolution")
        steps = gr.Number(value=1500, precision=0, label="Total steps")
        save_every = gr.Number(value=250, precision=0, label="Save every")
    with gr.Row():
        lr = gr.Number(value=5e-5, label="Learning rate")
        rank = gr.Number(value=16, precision=0, label="Rank")
        alpha = gr.Number(value=16, precision=0, label="Alpha")
    gr.Markdown("## Resume optional")
    with gr.Row():
        resume_lora = gr.Textbox(value="", label="Resume LoRA path")
        resume_step = gr.Number(value=0, precision=0, label="Resume step")
    with gr.Row():
        start = gr.Button("Start training", variant="primary")
        stat = gr.Button("Refresh status")
        stop = gr.Button("Stop")
    status_box = gr.Textbox(label="Status", lines=4)
    log_box = gr.Textbox(label="Recent log", lines=28)
    inputs = [name, raw, dataset, trigger, caption, resolution, steps, save_every, lr, rank, alpha, resume_lora, resume_step]
    start.click(start_train, inputs=inputs, outputs=[status_box, log_box])
    stat.click(status, outputs=[status_box, log_box])
    stop.click(stop_train, outputs=[status_box, log_box])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
