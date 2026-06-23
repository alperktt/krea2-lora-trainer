#!/usr/bin/env python3
from pathlib import Path
import argparse

IMAGE_EXTS = {'.png','.jpg','.jpeg','.webp','.bmp'}

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='/home/alper/Desktop/train')
ap.add_argument('--trigger', default='yelizk2')
ap.add_argument('--caption', default='a portrait photo of {trigger} woman, realistic character, detailed face')
ap.add_argument('--overwrite', action='store_true')
args = ap.parse_args()
root = Path(args.dataset)
written = 0
for p in sorted(root.iterdir()):
    if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
        continue
    cap = p.with_suffix('.txt')
    if cap.exists() and not args.overwrite:
        print('skip', cap)
        continue
    text = args.caption.format(trigger=args.trigger)
    cap.write_text(text + '\n', encoding='utf-8')
    print('write', cap, '::', text)
    written += 1
print('written', written)
