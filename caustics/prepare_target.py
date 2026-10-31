
#!/usr/bin/env python3
"""Convert a grayscale/RGB PNG to the square density grid used by our OT solver.

The source image is fitted (not stretched) to the physical screen dimensions.
A small constant illumination floor keeps dark image regions positive.
The .txt grid is BOTTOM-UP row-major because our C++ model uses +Y upwards.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image', help='PNG/JPG target image: white is brightest')
    ap.add_argument('--output', default='build/image_target')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--width-mm', type=float, default=63.5)
    ap.add_argument('--height-mm', type=float, default=88.9)
    ap.add_argument('--floor', type=float, default=0.06,
                    help='Minimum brightness added everywhere (default: 0.06)')
    ap.add_argument('--invert', action='store_true', help='Invert black/white image')
    args = ap.parse_args()
    if args.size < 16 or args.size > 4096 or args.width_mm <= 0 or args.height_mm <= 0 or not 0 < args.floor <= 1:
        ap.error('Invalid grid size, dimensions, or floor')

    image = ImageOps.exif_transpose(Image.open(args.image)).convert('RGBA')
    # Composite transparency against black: transparent input means dark pixels.
    background = Image.new('RGBA', image.size, (0, 0, 0, 255))
    image = Image.alpha_composite(background, image).convert('L')
    if args.invert:
        image = ImageOps.invert(image)

    # Work in an intermediate canvas whose pixels are physically square.
    # The final grid is N x N in normalized UV coordinates, whose X and Y
    # spacings represent different physical distances on a rectangular plate.
    ratio = args.width_mm / args.height_mm
    if ratio <= 1:
        cw, ch = max(1, round(args.size * ratio)), args.size
    else:
        cw, ch = args.size, max(1, round(args.size / ratio))
    fitted = ImageOps.contain(image, (cw, ch), method=Image.Resampling.LANCZOS)
    canvas = Image.new('L', (cw, ch), color=0)
    canvas.paste(fitted, ((cw - fitted.width)//2, (ch - fitted.height)//2))
    normalized = canvas.resize((args.size, args.size), Image.Resampling.BILINEAR)
    brightness = np.asarray(normalized, dtype=np.float64) / 255.0
    density = args.floor + brightness
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    normalized.save(out / 'target_preview.png')

    # +Y is up in our C++ geometry; PNG images store their top scanline first.
    # The writer reverses scanlines so rows in the density file are bottom-up.
    with (out / 'density.txt').open('w', encoding='utf-8') as f:
        f.write(f'{args.size}\n')
        for row in density[::-1]:
            f.write(' '.join(f'{v:.10g}' for v in row) + '\n')
    print(f'Wrote {out / "density.txt"} and {out / "target_preview.png"}')
    print(f'OT grid: {args.size} x {args.size}; density min/max: {density.min():.4f}/{density.max():.4f}')
    print(f'Physical screen: {args.width_mm} x {args.height_mm} mm (image aspect preserved)')


if __name__ == '__main__':
    main()
