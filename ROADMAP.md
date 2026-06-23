# Krea 2 LoRA Trainer Roadmap

## Milestone 0 — Proven CLI core

- [x] Train LoRA on Krea 2 RAW/Base.
- [x] Generate Krea 2 Turbo samples from intermediate LoRA checkpoints.
- [x] RTX 3090-safe FP8 frozen-base path.
- [x] Basic checkpoint resume from LoRA weights.

## Milestone 1 — Usable local app

- [x] Minimal Gradio UI for launching training.
- [ ] UI dataset browser and caption editor.
- [ ] UI checkpoint list with latest-step detection.
- [ ] UI sample generation button.
- [ ] UI comparison gallery.

## Milestone 2 — Production training quality

- [ ] Save optimizer state and RNG state for true resume.
- [ ] LR scheduler options.
- [ ] Better timestep sampling options.
- [ ] Optional MLP LoRA targets.
- [ ] Dataset repeats / caption dropout.
- [ ] Validation prompt set.

## Milestone 3 — ComfyUI integration

- [ ] Determine ComfyUI Krea 2 LoRA key format.
- [ ] Add converter from `krea2-oss-lora` to ComfyUI-compatible safetensors.
- [ ] Add example Krea 2 workflow using trained LoRA.
- [ ] Native custom node later if needed.

## Milestone 4 — Release

- [ ] Clean packaging.
- [ ] Example screenshots.
- [ ] GitHub Actions lint smoke test.
- [ ] Versioned release.
