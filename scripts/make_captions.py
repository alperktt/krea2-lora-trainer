#!/usr/bin/env python3
from pathlib import Path
import argparse

IMAGE_EXTS = {'.png','.jpg','.jpeg','.webp','.bmp'}

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', default='data/example')
ap.add_argument('--trigger', default='k2trigger')
ap.add_argument('--concept', default='subject', help='person, character, style, object, product, etc.')
ap.add_argument('--caption', default=None, help='Full caption template. Use {trigger} and {concept}.')
args = ap.parse_args()
root=Path(args.dataset)
if args.caption:
    caption=args.caption.format(trigger=args.trigger, concept=args.concept)
else:
    caption=f'a high quality image of {args.trigger} {args.concept}'
count=0
for img in sorted(root.iterdir() if root.exists() else []):
    if img.suffix.lower() not in IMAGE_EXTS:
        continue
    txt=img.with_suffix('.txt')
    if not txt.exists():
        txt.write_text(caption+'\n', encoding='utf-8')
        count+=1
print(f'wrote {count} captions in {root}')
print(f'caption: {caption}')
