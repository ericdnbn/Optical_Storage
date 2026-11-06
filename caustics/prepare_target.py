#!/usr/bin/env python3
"""Prepare a positive bottom-up irradiance grid for the caustics C++ OT solver.

No optional switches: preserves the original prepare_target.py behavior.
Optional transforms act on a physically square-pixel intermediate canvas.
OCR text replacement is opt-in, never a silent part of the default pipeline.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
import copy


def box4(value, *, normalized=False):
    try:
        numbers = [float(x.strip()) for x in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected x0,y0,x1,y1') from exc
    if len(numbers) != 4 or not (numbers[0] < numbers[2] and numbers[1] < numbers[3]):
        raise argparse.ArgumentTypeError('Expected x0,y0,x1,y1 with x0<x1 and y0<y1')
    if normalized and not all(0 <= n <= 1 for n in numbers):
        raise argparse.ArgumentTypeError('Text box fractions must be within [0,1]')
    return numbers


def auto_crop(image, tolerance):
    a = np.asarray(image, dtype=np.int16)
    corners = np.array([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]])
    background = float(np.median(corners))
    mask = np.abs(a - background) > tolerance * 255
    ys, xs = np.where(mask)
    if len(xs) == 0:
        print('Warning: auto-crop found no distinct content; leaving image unchanged')
        return image
    return image.crop((int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1))


def preserve_line_art(
    canvas,
    pitch_mm,
    radius_mm=1.5,
    strength=0.75,
    ink_low=7.0,
    ink_high=22.0,
    paper_min=160.0,
    debug_mask_path=None,
):
    """
    Selectively clean bright paper while protecting darker ink.

    Intended for historical engravings, diagrams, sketches,
    handwriting, and other dark-on-light line art.

    No thresholding, erosion, or median filtering is applied
    to the protected ink.

    Parameters
    ----------
    canvas : PIL.Image
        Grayscale image, mode 'L'.
    pitch_mm : float
        Approximate physical width of a canvas pixel in mm.
    radius_mm : float
        Neighborhood size for estimating paper brightness.
    strength : float
        Background cleaning amount, from 0 to 1.
    ink_low, ink_high : float
        Local contrast thresholds for ink protection,
        measured in grayscale levels (0..255).
    paper_min : float
        Grayscale brightness below which cleaning is reduced.
        This also protects intentional black margins.
    debug_mask_path : str or Path, optional
        Save an image showing protected ink regions.

    Returns
    -------
    PIL.Image
        Cleaned grayscale image.
    """

    if canvas.mode != "L":
        canvas = canvas.convert("L")

    if pitch_mm <= 0 or radius_mm <= 0:
        raise ValueError(
            "Physical pixel pitch and radius must be positive"
        )

    if not 0 <= strength <= 1:
        raise ValueError(
            "Line-art strength must be between 0 and 1"
        )

    if not 0 <= ink_low < ink_high <= 255:
        raise ValueError(
            "Invalid ink protection thresholds"
        )

    if not 0 <= paper_min < 255:
        raise ValueError(
            "Invalid minimum paper brightness"
        )

    def smoothstep(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    src = np.asarray(
        canvas, dtype=np.float32
    )

    # Estimate the local bright paper level.
    # A maximum filter bridges over narrow dark strokes
    # without modifying the original image itself.
    radius_px = max(
        1, round(radius_mm / pitch_mm)
    )

    if radius_px > 60:
        raise ValueError(
            "Line-art radius is too large for this canvas"
        )

    kernel = 2 * radius_px + 1

    bright_estimate = canvas.filter(
        ImageFilter.MaxFilter(kernel)
    )

    paper = np.asarray(
        bright_estimate.filter(
            ImageFilter.GaussianBlur(
                radius=max(0.5, radius_px / 3.0)
            )
        ),
        dtype=np.float32
    )

    # Measure how much darker each pixel is than
    # its locally estimated paper background.
    darkness = np.maximum(
        paper - src, 0.0
    )

    # Soft ink protection:
    # 0 = likely paper
    # 1 = protect original ink completely
    ink_protection = smoothstep(
        (darkness - ink_low) /
        (ink_high - ink_low)
    )

    # Only brighten pixels that are themselves
    # reasonably light. This avoids changing
    # black letterboxing and large dark graphics.
    paper_eligible = smoothstep(
        (src - paper_min) / 30.0
    )

    # Clean paper but preserve ink.
    cleaning_weight = (
        strength
        * (1.0 - ink_protection)
        * paper_eligible
    )

    result = (
        src
        + cleaning_weight * (255.0 - src)
    )

    result = np.uint8(
        np.rint(np.clip(result, 0, 255))
    )

    if debug_mask_path is not None:
        mask = np.uint8(
            np.rint(ink_protection * 255)
        )

        Image.fromarray(mask, mode="L").save(
            debug_mask_path
        )

    return Image.fromarray(result, mode="L")



def font_for(size, specified):
    candidates = [specified] if specified else [
        'DejaVuSans-Bold.ttf',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        '/Library/Fonts/Arial Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except (OSError, ValueError):
            pass
    if specified:
        raise ValueError(f'Unable to load requested font: {specified}')
    try:
        return ImageFont.load_default(size=size)
    except TypeError as exc:
        raise RuntimeError('No scalable font available; pass --font /path/to/font.ttf') from exc


def layout_text(draw, text, font, max_width):
    lines = []
    for paragraph in text.splitlines():
        if not paragraph.strip():
            lines.append('')
            continue
        line = ''
        for word in paragraph.split():
            candidate = (line + ' ' + word).strip()
            if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
                line = candidate
            else:
                if line:
                    lines.append(line)
                line = word
        lines.append(line)
    return lines


def replace_text(canvas, a, out):
    u0, v0, u1, v1 = a.text_box
    w, h = canvas.size
    region = (round(u0*w), round(v0*h), round(u1*w), round(v1*h))
    x0, y0, x1, y1 = region
    if x1-x0 < 8 or y1-y0 < 8:
        raise ValueError('--text-box is too small in the target canvas')
    text = a.block_text
    if a.ocr_block_text:
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:
            raise RuntimeError('OCR requires: python -m pip install pytesseract; also install the Tesseract executable') from exc
        try:
            data = pytesseract.image_to_data(canvas.crop(region), config='--psm 6', output_type=Output.DICT)
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError('Tesseract executable not found; on macOS: brew install tesseract') from exc
        words = [(word.strip(), float(conf)) for word, conf in zip(data['text'], data['conf'])
                 if word.strip() and float(conf) >= 0]
        text = ' '.join(word for word, _ in words)
        confidence = sum(c for _, c in words)/len(words) if words else 0
        print(f'OCR read: {text!r}; mean confidence: {confidence:.1f}')
        (out / 'ocr_transcription.txt').write_text(f'{text}\nMean confidence: {confidence:.1f}\n', encoding='utf-8')
        if not text or confidence < a.ocr_min_confidence:
            raise ValueError('OCR confidence too low; use --block-text with verified text instead')
    if not text or not text.strip():
        raise ValueError('Empty replacement text')
    text = text.upper()

    # Estimate background from the selected region's border, not its center.
    arr = np.asarray(canvas.crop(region), dtype=np.uint8)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    bg = int(np.median(border))
    fg = 255 if (a.text_color == 'bright' or (a.text_color == 'auto' and bg < 128)) else 0
    if a.text_color == 'dark':
        fg = 0
    if a.text_color == 'bright':
        fg = 255
    background_value = 0 if fg == 255 else 255  # high-contrast solid field
    canvas = canvas.copy()
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((x0, y0, x1-1, y1-1), fill=background_value)
    pad = max(1, round(min(x1-x0, y1-y0)*0.05))
    usable_w, usable_h = x1-x0-2*pad, y1-y0-2*pad
    fit = None
    for font_size in range(min(usable_h, 300), 5, -1):
        font = font_for(font_size, a.font)
        lines = layout_text(draw, text, font, usable_w)
        line_height = max(1, round(font_size*1.22))
        widest = max((draw.textbbox((0,0), line or ' ', font=font)[2] for line in lines), default=0)
        if widest <= usable_w and len(lines)*line_height <= usable_h:
            fit = (font, lines, line_height)
            break
    if fit is None:
        raise ValueError('Replacement text does not fit --text-box; enlarge the box or shorten text')
    font, lines, lh = fit
    y = y0 + (y1-y0-len(lines)*lh)//2
    for line in lines:
        bb = draw.textbbox((0, 0), line, font=font)
        text_w = bb[2]-bb[0]
        x = x0 + (x1-x0-text_w)//2 - bb[0]
        draw.text((x, y-bb[1]), line, font=font, fill=fg)
        y += lh
    print(f'Replaced text in normalized region {a.text_box} with {text!r}')
    return canvas


def feature_warning(canvas, threshold, min_mm, polarity, mm_per_pixel,
                    content_bbox=None):
    # Heuristic: for a thresholded foreground pixel, approximate local stroke
    # thickness by the shorter horizontal/vertical same-color run.
    arr = np.asarray(canvas, dtype=np.uint8)
    mask = arr <= round(threshold*255) if polarity == 'dark' else arr >= round(threshold*255)
    # Exclude any black letterboxing introduced by ImageOps.contain.
    if content_bbox is not None:
        x0, y0, x1, y1 = content_bbox
        inside = np.zeros_like(mask, dtype=bool)
        inside[y0:y1, x0:x1] = True
        mask &= inside
    h, w = mask.shape
    xrun = np.zeros((h, w), dtype=np.uint16)
    yrun = np.zeros((h, w), dtype=np.uint16)
    for row in range(h):
        changes = np.flatnonzero(np.diff(np.r_[False, mask[row], False]))
        for lo, hi in zip(changes[::2], changes[1::2]):
            xrun[row, lo:hi] = hi-lo
    for col in range(w):
        changes = np.flatnonzero(np.diff(np.r_[False, mask[:,col], False]))
        for lo, hi in zip(changes[::2], changes[1::2]):
            yrun[lo:hi, col] = hi-lo
    sizes = np.minimum(xrun[mask], yrun[mask]).astype(float)*mm_per_pixel
    if not sizes.size:
        print('Feature warning: no foreground pixels identified at selected threshold')
        return {'foreground_pixels': 0, 'status': 'empty'}
    fraction = float(np.mean(sizes < min_mm))
    percentile10 = float(np.percentile(sizes, 10))
    print(f'Feature check (heuristic): 10th-percentile local stroke={percentile10:.3f} mm; '
          f'{fraction:.1%} of foreground pixels have a run thinner than {min_mm:g} mm')
    if fraction > .005:
        print('WARNING: fine features detected. Consider crop/scale, --thicken-mm, or text replacement.')
    return {'foreground_pixels': int(sizes.size), 'percentile_10_mm': percentile10,
            'fraction_under_min': fraction, 'min_feature_mm': min_mm,
            'note': 'Orthogonal run-length heuristic, not a verified optical resolution estimate.'}


def ink_binary(canvas, polarity="dark", threshold=0.5):
    """Identify foreground ink using a grayscale threshold."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")

    values = np.asarray(canvas.convert("L"), dtype=np.uint8)

    if polarity == "dark":
        return values < threshold * 255
    return values > threshold * 255


def disk(radius_px):
    """Circular neighborhood measured in canvas pixels."""
    rr = max(1, int(np.ceil(radius_px)))
    yy, xx = np.mgrid[-rr:rr+1, -rr:rr+1]
    return xx**2 + yy**2 <= radius_px**2 + 1e-6


# ============================================================
# FEATURE 1: ADAPTIVE STROKE THICKENING
# ============================================================

def adaptive_stroke_thicken(
    canvas,
    pitch_mm,
    min_width_mm,
    ink="dark",
    threshold=0.5,
    min_component_mm2=0.0,
    debug_path=None,
):
    """
    Selectively enlarge thin strokes toward min_width_mm.

    Uses a distance-transform ridge to approximate stroke
    centerlines, rather than dilating the entire image.

    This is an image-processing heuristic. It may merge
    neighboring lines if the requested width is too large.
    """
    from scipy import ndimage as ndi

    if pitch_mm <= 0 or min_width_mm <= 0:
        raise ValueError("Pixel pitch and stroke width must be positive")
    if min_component_mm2 < 0:
        raise ValueError("Minimum component area must be nonnegative")

    src = np.asarray(canvas.convert("L"), dtype=np.float32)
    mask = ink_binary(canvas, ink, threshold)

    if not mask.any():
        print("Adaptive stroke: no ink detected")
        return canvas.copy()

    # Distance from each ink pixel to the nearest background.
    dist = ndi.distance_transform_edt(mask)

    # Approximate medial ridges of the foreground.
    ridge = mask & (
        dist >= ndi.maximum_filter(
            dist, size=3, mode="constant"
        ) - 1e-6
    )

    # Approximate local stroke diameter.
    local_width_mm = (
        np.maximum(0.0, 2.0 * dist - 1.0) * pitch_mm
    )

    # Select only ridge pixels in strokes below target width.
    centers = ridge & (local_width_mm < min_width_mm)

    # Optional removal of tiny disconnected noise components.
    if min_component_mm2 > 0:
        labels, _ = ndi.label(
            mask,
            structure=np.ones((3, 3), dtype=bool)
        )
        counts = np.bincount(labels.ravel())
        component_area = counts[labels] * pitch_mm**2
        centers &= component_area >= min_component_mm2

    if not centers.any():
        print("Adaptive stroke: no thin strokes detected")
        return canvas.copy()

    # Add a minimum-width disc around selected ridge pixels.
    radius_px = max(
        0.5,
        min_width_mm / (2.0 * pitch_mm)
    )

    expanded = ndi.binary_dilation(
        centers,
        structure=disk(radius_px)
    )

    added = expanded & ~mask

    # Preserve local ink tone by finding the nearest
    # original foreground pixel.
    nearest = ndi.distance_transform_edt(
        ~mask,
        return_distances=False,
        return_indices=True
    )

    inherited_ink = src[nearest[0], nearest[1]]

    # Antialias newly added pixels without changing
    # the original protected foreground.
    opacity = ndi.gaussian_filter(
        added.astype(np.float32),
        sigma=0.4
    )

    opacity[mask] = 0.0
    opacity[~expanded] = 0.0

    result = (
        src * (1.0 - opacity)
        + inherited_ink * opacity
    )

    if debug_path is not None:
        Image.fromarray(
            added.astype(np.uint8) * 255,
            mode="L"
        ).save(debug_path)

    print(
        f"Adaptive stroke: added {int(added.sum()):,} "
        f"pixels toward ~{min_width_mm:g} mm width"
    )

    return Image.fromarray(
        np.rint(result).clip(0, 255).astype(np.uint8),
        mode="L"
    )


# ============================================================
# FEATURE 2: MULTIPLE TEXT REGION REPLACEMENT
# ============================================================

def replace_multiple_text_regions(
    canvas,
    args,
    output_dir,
    regions_file,
):
    """
    Replace multiple manually verified text regions.

    JSON format:
    [
      {
        "box": [u0, v0, u1, v1],
        "text": "REPLACEMENT",
        "text_color": "dark",
        "font": null
      }
    ]

    Box coordinates are normalized [0,1].
    Origin is upper left, before bottom-up OT export.

    Reuses our existing replace_text() implementation.
    """
    path = Path(regions_file)
    regions = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(regions, list):
        raise ValueError("--text-regions requires a JSON array")
    if not regions:
        print("No text regions in JSON; leaving image unchanged")
        return canvas.copy()

    validated = []

    for idx, entry in enumerate(regions, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Text region {idx}: expected object")

        box = entry.get("box")
        content = entry.get("text")

        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(
                isinstance(q, (int, float)) and np.isfinite(q)
                for q in box
            )
            or not (
                0 <= box[0] < box[2] <= 1
                and 0 <= box[1] < box[3] <= 1
            )
        ):
            raise ValueError(
                f"Text region {idx}: invalid normalized box"
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Text region {idx}: verified text required"
            )

        color = entry.get("text_color", args.text_color)
        if color not in ("auto", "dark", "bright"):
            raise ValueError(
                f"Text region {idx}: invalid text color"
            )

        font = entry.get("font", args.font)
        if font is not None and not isinstance(font, str):
            raise ValueError(
                f"Text region {idx}: font must be a path string"
            )

        validated.append((box, content, color, font))

    # Prevent later text boxes erasing earlier replacements.
    for i, (a, _, _, _) in enumerate(validated):
        for j in range(i):
            b = validated[j][0]

            overlaps = (
                min(a[2], b[2]) > max(a[0], b[0])
                and min(a[3], b[3]) > max(a[1], b[1])
            )

            if overlaps:
                raise ValueError(
                    f"Text regions {j+1} and {i+1} overlap"
                )

    for box, content, color, font in validated:
        local_args = copy.copy(args)

        local_args.text_box = box
        local_args.block_text = content
        local_args.ocr_block_text = False
        local_args.text_color = color
        local_args.font = font

        try:
            canvas = replace_text(
                canvas,
                local_args,
                output_dir
            )
        except ValueError as exc:
            if "does not fit --text-box" not in str(exc):
                raise

            print(
                f"WARNING: Skipping text {content!r} "
                f"in region {box}: {exc}"
            )

    print(
        f"Replaced {len(validated)} verified text regions"
    )

    return canvas


# ============================================================
# FEATURE 3: PROJECTION-AWARE DETAIL SIMPLIFICATION
# ============================================================

def simplify_for_projection(
    canvas,
    pitch_mm,
    min_feature_mm,
    ink="dark",
    threshold=0.5,
    fill_small_holes=False,
    bridge_gap_mm=0.0,
    debug_path=None,
):
    """
    Simplify features smaller than a specified physical size.

    Primary operation:
      Remove tiny disconnected ink components.

    Optional operations:
      Fill tiny enclosed holes.
      Bridge narrow gaps using binary closing.

    Long thin lines are not automatically removed, even
    when their stroke width is below min_feature_mm.

    This is a heuristic based on physical feature size,
    not a full optical forward-model optimization.
    """
    from scipy import ndimage as ndi

    if pitch_mm <= 0 or min_feature_mm <= 0:
        raise ValueError("Feature size and pitch must be positive")
    if bridge_gap_mm < 0:
        raise ValueError("Gap width must be nonnegative")

    src = np.asarray(canvas.convert("L"), dtype=np.float32)
    mask = ink_binary(canvas, ink, threshold)
    current = mask.copy()

    # Detect connected foreground components.
    labels, count = ndi.label(
        mask,
        structure=np.ones((3, 3), dtype=bool)
    )

    regions = ndi.find_objects(labels)
    counts = np.bincount(
        labels.ravel(),
        minlength=count + 1
    )

    # Only remove components small in both dimensions.
    max_area_mm2 = np.pi * (min_feature_mm / 2.0)**2
    removed_components = 0

    for k, bounds in enumerate(regions, 1):
        if bounds is None:
            continue

        height_mm = (
            bounds[0].stop - bounds[0].start
        ) * pitch_mm

        width_mm = (
            bounds[1].stop - bounds[1].start
        ) * pitch_mm

        area_mm2 = counts[k] * pitch_mm**2

        if (
            max(height_mm, width_mm) < min_feature_mm
            and area_mm2 < max_area_mm2
        ):
            current[bounds] &= labels[bounds] != k
            removed_components += 1

    # Optionally fill small enclosed background holes.
    filled_holes = 0

    if fill_small_holes:
        enclosed = ndi.binary_fill_holes(current) & ~current

        hole_labels, hole_count = ndi.label(
            enclosed,
            structure=np.ones((3, 3), dtype=bool)
        )

        hole_counts = np.bincount(
            hole_labels.ravel(),
            minlength=hole_count + 1
        )

        for k, bounds in enumerate(
            ndi.find_objects(hole_labels), 1
        ):
            if bounds is None:
                continue

            height_mm = (
                bounds[0].stop - bounds[0].start
            ) * pitch_mm

            width_mm = (
                bounds[1].stop - bounds[1].start
            ) * pitch_mm

            area_mm2 = hole_counts[k] * pitch_mm**2

            if (
                max(height_mm, width_mm) < min_feature_mm
                and area_mm2 < max_area_mm2
            ):
                current[bounds] |= hole_labels[bounds] == k
                filled_holes += 1

    # Optional gap bridging.
    if bridge_gap_mm > 0:
        radius_px = bridge_gap_mm / (2 * pitch_mm)

        if radius_px >= 1:
            footprint = disk(radius_px)

            # Pad so features touching the image boundary
            # are not accidentally eroded by closing.
            pad = footprint.shape[0]

            padded = np.pad(
                current,
                pad,
                mode="constant",
                constant_values=False
            )

            closed = ndi.binary_closing(
                padded,
                structure=footprint
            )

            current = closed[
                pad:-pad,
                pad:-pad
            ]

        else:
            print(
                "Projection simplification: gap threshold "
                "too small at this canvas resolution"
            )

    removed = mask & ~current
    added = current & ~mask
    result = src.copy()

    # Restore removed ink using nearby background tone.
    if removed.any():
        nearest_paper = ndi.distance_transform_edt(
            mask,
            return_distances=False,
            return_indices=True
        )

        result[removed] = src[
            nearest_paper[0][removed],
            nearest_paper[1][removed]
        ]

    # Fill added ink using the nearest existing ink tone.
    if added.any():
        nearest_ink = ndi.distance_transform_edt(
            ~mask,
            return_distances=False,
            return_indices=True
        )

        result[added] = src[
            nearest_ink[0][added],
            nearest_ink[1][added]
        ]

    if debug_path is not None:
        # Gray = unchanged, white = removed ink,
        # black = newly added ink.
        changes = np.full(
            src.shape, 128, dtype=np.uint8
        )
        changes[removed] = 255
        changes[added] = 0

        Image.fromarray(
            changes,
            mode="L"
        ).save(debug_path)

    print(
        f"Projection simplification: removed "
        f"{removed_components} tiny components, "
        f"filled {filled_holes} holes; "
        f"{int(removed.sum())} pixels removed, "
        f"{int(added.sum())} pixels added"
    )

    return Image.fromarray(
        np.rint(result).clip(0, 255).astype(np.uint8),
        mode="L"
    )

def fit_mapping_params(source_size, canvas_size, fit):
    sw, sh = source_size
    cw, ch = canvas_size

    if fit == "contain":
        scale = min(cw / sw, ch / sh)
        fw = sw * scale
        fh = sh * scale
        sx = sy = scale
        ox = (cw - fw) / 2.0
        oy = (ch - fh) / 2.0

    elif fit == "cover":
        scale = max(cw / sw, ch / sh)
        sx = sy = scale
        ox = (cw - sw * scale) / 2.0
        oy = (ch - sh * scale) / 2.0

    else:  # stretch
        sx = cw / sw
        sy = ch / sh
        ox = 0.0
        oy = 0.0

    return sx, sy, ox, oy


def map_box_to_canvas(box, sx, sy, ox, oy, canvas_w, canvas_h, scale=1):
    x0, y0, x1, y1 = box
    x0 = ox + sx * (x0 / scale)
    y0 = oy + sy * (y0 / scale)
    x1 = ox + sx * (x1 / scale)
    y1 = oy + sy * (y1 / scale)

    x0 = max(0.0, min(canvas_w, x0))
    y0 = max(0.0, min(canvas_h, y0))
    x1 = max(0.0, min(canvas_w, x1))
    y1 = max(0.0, min(canvas_h, y1))

    return [
        round(x0 / canvas_w, 6),
        round(y0 / canvas_h, 6),
        round(x1 / canvas_w, 6),
        round(y1 / canvas_h, 6),
    ]


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)

    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih

    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter

    return 0.0 if union <= 0 else inter / union


def union_box(a, b):
    return [
        min(a[0], b[0]),
        min(a[1], b[1]),
        max(a[2], b[2]),
        max(a[3], b[3]),
    ]


def merge_text_candidates(heuristic_candidates, ocr_candidates, overlap_iou=0.2):
    """Keep OCR boxes separate from heuristic candidates.

    Heuristic detection can include wires, shading or adjacent engraving.
    Never enlarge an OCR replacement box to the union of the two: that
    would erase unrelated graphics when block text is applied.
    """
    merged = [dict(item) for item in heuristic_candidates]
    merged.extend(dict(item) for item in ocr_candidates)
    merged.sort(key=lambda item: (item["box"][1], item["box"][0]))
    return merged


def detect_text_like_regions(
    source_image,
    canvas,
    fit,
    width_mm,
    height_mm,
    scale=2,
    darkness_threshold=18.0,
    min_width_mm=2.0,
    min_height_mm=0.7,
    max_height_mm=8.0,
    debug_path=None,
):
    """
    Detect likely writing regions even when OCR cannot read them.

    Returns candidate boxes with no transcription.
    """
    from scipy import ndimage as ndi

    src = source_image.convert("L")
    sw, sh = src.size
    cw, ch = canvas.size

    enlarged = src.resize(
        (sw * scale, sh * scale),
        Image.Resampling.LANCZOS
    )

    arr = np.asarray(enlarged, dtype=np.float32)

    # Estimate local paper brightness.
    window = max(15, int(round(min(arr.shape) * 0.03)))
    if window % 2 == 0:
        window += 1

    paper = ndi.maximum_filter(arr, size=window, mode="nearest")
    darkness = np.maximum(paper - arr, 0.0)

    # Candidate dark stroke mask.
    mask = darkness >= darkness_threshold

    # Remove tiny specks.
    mask = ndi.binary_opening(mask, structure=np.ones((2, 2), dtype=bool))

    # Merge letters into word-like / label-like blobs.
    horiz = np.ones((3, max(9, window // 2)), dtype=bool)
    vert = np.ones((max(3, window // 6), 3), dtype=bool)

    mask = ndi.binary_closing(mask, structure=horiz)
    mask = ndi.binary_closing(mask, structure=vert)

    labels, count = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    objects = ndi.find_objects(labels)

    sx, sy, ox, oy = fit_mapping_params((sw, sh), (cw, ch), fit)

    mm_per_px_x = width_mm / cw
    mm_per_px_y = height_mm / ch

    candidates = []

    for idx, slc in enumerate(objects, 1):
        if slc is None:
            continue

        y0, y1 = slc[0].start, slc[0].stop
        x0, x1 = slc[1].start, slc[1].stop

        w_px = x1 - x0
        h_px = y1 - y0

        # Convert from enlarged source pixels -> canvas mm.
        w_mm = (sx * (w_px / scale)) * mm_per_px_x
        h_mm = (sy * (h_px / scale)) * mm_per_px_y

        if w_mm < min_width_mm:
            continue
        if h_mm < min_height_mm or h_mm > max_height_mm:
            continue

        area = w_px * h_px
        fill = np.mean(labels[slc] == idx)
        aspect = w_px / max(1, h_px)

        # Loose heuristics for text-like regions.
        if aspect < 1.2:
            continue
        if fill < 0.03 or fill > 0.85:
            continue
        if area < 20:
            continue

        box = map_box_to_canvas(
            (x0, y0, x1, y1),
            sx, sy, ox, oy,
            cw, ch,
            scale=scale
        )

        if box[2] - box[0] < 0.01 or box[3] - box[1] < 0.005:
            continue

        candidates.append({
            "box": box,
            "text": "",
            "text_color": "dark",
            "confidence": 0.0,
            "source": "heuristic",
        })

    if debug_path is not None:
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(debug_path)

    return candidates

def auto_detect_text_regions(
    source_image,
    canvas,
    fit,
    output_dir,
    width_mm,
    height_mm,
    detect_mode="both",
    lang="eng",
    scale=1,
    detect_confidence=40.0,
    apply_confidence=85.0,
    replace_confidence=None,
    heuristic_darkness=18.0,
    heuristic_min_width_mm=2.0,
    heuristic_min_height_mm=0.7,
    heuristic_max_height_mm=8.0,
    heuristic_debug_path=None,
):
    """
    Detect likely writing regions and optionally OCR them.

    Outputs:
      text_candidates.json     - all detected likely text regions
      text_regions.json        - high-confidence regions eligible for replacement
      text_detection_preview.png
    """
    output_dir = Path(output_dir)
    replace_threshold = (
        apply_confidence
        if replace_confidence is None
        else replace_confidence
    )

    heuristic_candidates = []
    if detect_mode in ("heuristic", "both"):
        heuristic_candidates = detect_text_like_regions(
            source_image=source_image,
            canvas=canvas,
            fit=fit,
            width_mm=width_mm,
            height_mm=height_mm,
            scale=max(1, scale),
            darkness_threshold=heuristic_darkness,
            min_width_mm=heuristic_min_width_mm,
            min_height_mm=heuristic_min_height_mm,
            max_height_mm=heuristic_max_height_mm,
            debug_path=heuristic_debug_path,
        )

    ocr_candidates = []
    if detect_mode in ("ocr", "both"):
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:
            raise RuntimeError(
                "Install OCR support: python -m pip install pytesseract"
            ) from exc

        sw, sh = source_image.size
        cw, ch = canvas.size
        sx, sy, ox, oy = fit_mapping_params((sw, sh), (cw, ch), fit)

        enlarged = source_image.resize(
            (sw * scale, sh * scale),
            Image.Resampling.LANCZOS
        )

        try:
            data = pytesseract.image_to_data(
                enlarged,
                config="--psm 11",
                lang=lang,
                output_type=Output.DICT
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError(
                "Tesseract not installed: brew install tesseract"
            ) from exc
        except pytesseract.TesseractError as exc:
            raise RuntimeError(
                f"OCR failed: {exc}. Check tesseract --list-langs"
            ) from exc

        lines = {}

        for i, raw in enumerate(data["text"]):
            word = str(raw).strip()

            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                continue

            # Keep every recognized word in the line when estimating
            # confidence; filtering individual weak words first could
            # inflate the line score and erase an incomplete label.
            if not word or not np.isfinite(conf) or conf < 0:
                continue

            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])

            if w <= 0 or h <= 0:
                continue

            key = (
                data["block_num"][i],
                data["par_num"][i],
                data["line_num"][i]
            )

            lines.setdefault(key, []).append((x, y, x + w, y + h, word, conf))

        for words in lines.values():
            words.sort(key=lambda item: item[0])

            text = " ".join(item[4] for item in words).strip()
            if not text:
                continue

            conf = sum(item[5] * len(item[4]) for item in words) / max(
                1, sum(len(item[4]) for item in words)
            )
            if conf < detect_confidence:
                continue

            x0 = min(item[0] for item in words)
            y0 = min(item[1] for item in words)
            x1 = max(item[2] for item in words)
            y1 = max(item[3] for item in words)

            box = map_box_to_canvas(
                (x0, y0, x1, y1),
                sx, sy, ox, oy,
                cw, ch,
                scale=scale
            )

            ocr_candidates.append({
                "box": box,
                "text": text,
                "text_color": "dark",
                "confidence": round(conf, 1),
                "source": "ocr",
            })

    candidates = merge_text_candidates(
        heuristic_candidates,
        ocr_candidates
    )

    # Eligible for actual block-text replacement. OCR text only;
    # rank best first and reject overlapping replacement rectangles.
    accepted = []
    eligible = [item for item in candidates
                if item.get("source") == "ocr"
                and item.get("text", "").strip()
                and item.get("confidence", 0.0) >= replace_threshold]
    for item in sorted(eligible, key=lambda c: -c["confidence"]):
        b = item["box"]
        overlaps = any(
            min(b[2], other["box"][2]) > max(b[0], other["box"][0])
            and min(b[3], other["box"][3]) > max(b[1], other["box"][1])
            for other in accepted
        )
        if overlaps:
            print(f"WARNING: skipping overlapping OCR box for {item['text']!r}")
            continue
        accepted.append(dict(item))
    accepted.sort(key=lambda c: (c["box"][1], c["box"][0]))

    (output_dir / "text_candidates.json").write_text(
        json.dumps(candidates, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )

    (output_dir / "text_regions.json").write_text(
        json.dumps(accepted, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )

    # Preview
    annotated = canvas.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = canvas.size

    for item in candidates:
        u0, v0, u1, v1 = item["box"]

        if item in accepted:
            color = "#16863d"   # green = auto-replace eligible
        elif item.get("source") == "ocr":
            color = "#e49a18"   # orange = OCR saw text, low confidence
        elif item.get("source") == "heuristic":
            color = "#2e6de6"   # blue = text-like region, unreadable
        else:
            color = "#8c49d8"   # purple = merged / mixed

        draw.rectangle(
            (
                round(u0 * w),
                round(v0 * h),
                round(u1 * w),
                round(v1 * h)
            ),
            outline=color,
            width=2
        )

    annotated.save(output_dir / "text_detection_preview.png")

    print(
        f"Detected {len(candidates)} likely text regions; "
        f"{len(accepted)} eligible for automatic replacement "
        f"(threshold={replace_threshold:.1f})."
    )

    return accepted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image', help='PNG/JPEG target; white receives more light')
    ap.add_argument('--output', default='build/image_target')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--width-mm', type=float, default=63.5)
    ap.add_argument('--height-mm', type=float, default=88.9)
    ap.add_argument('--floor', type=float, default=.06)
    ap.add_argument('--invert', action='store_true')
    # Optional background cleanup that protects line art.
    ap.add_argument('--line-art-preserve', action='store_true', help='Clean bright paper while preserving dark strokes')
    ap.add_argument('--line-art-strength', type=float, default=0.75, help='Background cleaning strength, 0..1')
    ap.add_argument('--line-art-radius-mm', type=float, default=1.5, help='Local paper estimation radius in millimeters')
    ap.add_argument('--line-art-ink-low', type=float, default=7.0, help='Local contrast where ink protection begins')
    ap.add_argument('--line-art-ink-high', type=float, default=22.0, help='Local contrast where ink is fully protected')
    ap.add_argument('--line-art-paper-min', type=float, default=160.0, help='Brightness below which cleanup is reduced')
    ap.add_argument('--line-art-debug', action='store_true', help='Save the ink-protection mask')
    ap.add_argument('--crop', type=lambda v: box4(v), metavar='X0,Y0,X1,Y1',
                    help='Manual crop in original image pixel coordinates')
    ap.add_argument('--auto-crop', action='store_true', help='Crop contrasting content using corner background')
    ap.add_argument('--crop-tolerance', type=float, default=.08)
    ap.add_argument('--fit', choices=['contain','cover','stretch'], default='contain')
    ap.add_argument('--brightness', type=float, default=1.0)
    ap.add_argument('--contrast', type=float, default=1.0)
    ap.add_argument('--gamma', type=float, default=1.0,
                    help='>1 brightens midtones; <1 darkens midtones')
    ap.add_argument('--tone-map', choices=['none','autocontrast','equalize'], default='none')
    ap.add_argument('--denoise', type=int, default=0,
                    help='Median filter kernel (odd >=3 px), 0=off')
    ap.add_argument('--denoise-mm', type=float, default=0.0,
                    help='Optional physical median kernel diameter in mm')
    ap.add_argument('--posterize-levels', type=int, default=0,
                    help='Simplify shading to 2..32 levels; 0=off')
    ap.add_argument('--sharpen', type=float, default=0.0,
                    help='Unsharp-mask strength: 0=off, 1=100%%')
    ap.add_argument('--sharpen-radius', type=float, default=1.2, help='Radius in intermediate canvas pixels')
    ap.add_argument('--sharpen-radius-mm', type=float, default=None,
                    help='Physical radius in mm; overrides --sharpen-radius')
    ap.add_argument('--threshold', type=float, default=None, help='Binarize grayscale at 0..1')
    ap.add_argument('--thicken-mm', type=float, default=0.0,
                    help='Approximate total increase in stroke width (millimeters)')
    ap.add_argument('--ink', choices=['dark','bright'], default='dark',
                    help='Foreground color for thickening and feature checks')
    ap.add_argument('--min-feature-mm', type=float, default=None,
                    help='Opt-in warning for smaller local strokes, in millimeters')
    ap.add_argument('--feature-threshold', type=float, default=.5)
    # Adaptive stroke thickening
    ap.add_argument('--adaptive-stroke-mm', type=float, default=None, help='Selectively thicken strokes toward this width in mm')
    ap.add_argument('--stroke-min-component-mm2', type=float, default=0.0, help='Ignore small disconnected dots when thickening')
    ap.add_argument('--stroke-debug', action='store_true', help='Save a mask showing added stroke pixels')
    # Projection-aware simplification
    ap.add_argument('--simplify-min-feature-mm', type=float, default=None, help='Remove tiny isolated marks below this size')
    ap.add_argument('--simplify-fill-small-holes', action='store_true', help='Also fill enclosed small holes')
    ap.add_argument('--simplify-bridge-gap-mm', type=float, default=0.0, help='Optionally bridge narrow gaps; may merge lines')
    ap.add_argument('--simplify-debug', action='store_true', help='Save a map of changed pixels')
    # Multiple verified text replacements
    # Use str, not Path, to preserve settings.json serialization.
    ap.add_argument("--text-regions", nargs="?", const="auto", default=None, help="Automatically detect text, or specify an existing JSON file")
    ap.add_argument("--text-auto-apply", action="store_true", help="Automatically redraw confidently recognized text")
    ap.add_argument("--ocr-detect-confidence", type=float, default=40.0)
    ap.add_argument("--ocr-apply-confidence", type=float, default=85.0)
    ap.add_argument("--ocr-scale", type=int, default=1, choices=(1, 2, 3, 4))
    ap.add_argument("--ocr-lang", default="eng")
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--block-text', help='Verified text to retypeset in --text-box')
    group.add_argument('--ocr-block-text', action='store_true', help='Experimental OCR + uppercase block-text replacement (requires pytesseract)')
    ap.add_argument('--text-box', type=lambda v: box4(v, normalized=True), metavar='U0,V0,U1,V1', help='Fractional [0..1] crop of final fitted canvas; origin top-left')
    ap.add_argument('--font', help='Optional local TrueType font path (.ttf)')
    ap.add_argument('--text-color', choices=['auto','dark','bright'], default='auto')
    ap.add_argument('--ocr-min-confidence', type=float, default=60.0)
    ap.add_argument("--text-detect-mode", choices=("ocr", "heuristic", "both"), default="both", help="How to find likely writing regions")
    ap.add_argument("--text-replace-confidence", type=float, default=None, help="Confidence threshold for automatic text replacement; if omitted, uses --ocr-apply-confidence")
    ap.add_argument("--text-detect-darkness", type=float, default=18.0, help="Darkness threshold for heuristic text-region detection (0..255)")
    ap.add_argument("--text-detect-min-width-mm", type=float, default=2.0, help="Minimum physical width of a detected text-like region")
    ap.add_argument("--text-detect-min-height-mm", type=float, default=0.7, help="Minimum physical height of a detected text-like region")
    ap.add_argument("--text-detect-max-height-mm", type=float, default=8.0, help="Maximum physical height of a detected text-like region")
    ap.add_argument("--text-detect-debug", action="store_true", help="Save heuristic text detection mask")
    a = ap.parse_args()

    if (not 16 <= a.size <= 4096 or a.width_mm <= 0 or a.height_mm <= 0
        or not 0 < a.floor <= 1 or a.crop_tolerance < 0 or a.crop_tolerance > 1
        or a.brightness <= 0 or a.contrast <= 0 or a.gamma <= 0 or a.sharpen < 0
        or a.sharpen_radius <= 0 or a.thicken_mm < 0 or a.denoise_mm < 0
        or (a.sharpen_radius_mm is not None and a.sharpen_radius_mm <= 0)
        or (a.denoise != 0 and (a.denoise < 3 or a.denoise % 2 == 0))
        or (a.posterize_levels != 0 and not 2 <= a.posterize_levels <= 32)
        or (a.threshold is not None and not 0 <= a.threshold <= 1)
        or not 0 <= a.feature_threshold <= 1
        or (a.min_feature_mm is not None and a.min_feature_mm <= 0)
        or not 0 <= a.ocr_min_confidence <= 100):
        ap.error('Invalid numeric argument')
    if bool(a.block_text is not None or a.ocr_block_text) != bool(a.text_box is not None):
        ap.error('--text-box is required with --block-text/--ocr-block-text (and vice versa)')
    if (
        (a.adaptive_stroke_mm is not None
        and a.adaptive_stroke_mm <= 0)
        or a.stroke_min_component_mm2 < 0
        or (a.simplify_min_feature_mm is not None
            and a.simplify_min_feature_mm <= 0)
        or a.simplify_bridge_gap_mm < 0
    ):
        ap.error("Invalid stroke or simplification dimensions")

    if a.adaptive_stroke_mm is not None and a.thicken_mm > 0:
        ap.error(
            "Use either --adaptive-stroke-mm or --thicken-mm"
        )

    if (
        a.simplify_fill_small_holes
        or a.simplify_bridge_gap_mm > 0
    ) and a.simplify_min_feature_mm is None:
        ap.error(
            "--simplify-min-feature-mm is required "
            "for simplification extras"
        )

    if a.text_regions is not None and (
        a.block_text is not None
        or a.ocr_block_text
        or a.text_box is not None
    ):
        ap.error(
            "--text-regions cannot be combined with "
            "--text-box or --block-text"
        )
    if a.text_auto_apply and a.text_regions != "auto":
        ap.error("--text-auto-apply requires --text-regions auto")
    if not (0 <= a.ocr_detect_confidence <= 100
            and 0 <= a.ocr_apply_confidence <= 100
            and (a.text_replace_confidence is None
                 or 0 <= a.text_replace_confidence <= 100)):
        ap.error("OCR confidence thresholds must be between 0 and 100")
    replace_threshold = (a.ocr_apply_confidence if a.text_replace_confidence is None
                         else a.text_replace_confidence)
    if (a.text_regions == "auto" and a.text_detect_mode != "heuristic"
            and a.ocr_detect_confidence > replace_threshold):
        ap.error("--ocr-detect-confidence must not exceed the replacement threshold")
    if (a.text_detect_min_width_mm <= 0
            or a.text_detect_min_height_mm <= 0
            or a.text_detect_max_height_mm <= 0
            or a.text_detect_min_height_mm > a.text_detect_max_height_mm
            or not 0 <= a.text_detect_darkness <= 255):
        ap.error("Invalid heuristic text-detection parameters")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    image = ImageOps.exif_transpose(Image.open(a.image)).convert('RGBA')
    background = Image.new('RGBA', image.size, (0,0,0,255))
    image = Image.alpha_composite(background, image).convert('L')
    if a.crop:
        x0,y0,x1,y1 = map(round, a.crop)
        if x0 < 0 or y0 < 0 or x1 > image.width or y1 > image.height:
            ap.error('--crop rectangle extends outside image')
        image = image.crop((x0,y0,x1,y1))
    if a.invert:
        image = ImageOps.invert(image)
    if a.auto_crop:
        image = auto_crop(image, a.crop_tolerance)
    # Preserve the original-resolution image for OCR.
    ocr_source = image.copy()
    # Preserve the original pixel-aspect-correct behavior exactly by default.
    ratio = a.width_mm/a.height_mm
    if ratio <= 1:
        cw,ch = max(1,round(a.size*ratio)),a.size
    else:
        cw,ch = a.size,max(1,round(a.size/ratio))
    if a.fit == 'contain':
        fitted = ImageOps.contain(image, (cw,ch), method=Image.Resampling.LANCZOS)
        canvas = Image.new('L',(cw,ch),color=0)
        canvas.paste(fitted,((cw-fitted.width)//2,(ch-fitted.height)//2))
    elif a.fit == 'cover':
        canvas = ImageOps.fit(image,(cw,ch),method=Image.Resampling.LANCZOS)
    else:
        canvas = image.resize((cw,ch),Image.Resampling.LANCZOS)

    if a.fit == 'contain':
        margin_x = (cw - fitted.width) // 2
        margin_y = (ch - fitted.height) // 2
        content_bbox = (margin_x, margin_y,
                        margin_x + fitted.width, margin_y + fitted.height)
    else:
        content_bbox = (0, 0, cw, ch)

    pitch = .5*(a.width_mm/cw + a.height_mm/ch)
    # Optional line-art preservation / paper cleanup.
    if a.line_art_preserve:
        canvas = preserve_line_art(
            canvas,
            pitch_mm=pitch,
            radius_mm=a.line_art_radius_mm,
            strength=a.line_art_strength,
            ink_low=a.line_art_ink_low,
            ink_high=a.line_art_ink_high,
            paper_min=a.line_art_paper_min,
            debug_mask_path=(
                out / "line_art_protection_mask.png"
                if a.line_art_debug
                else None
            ),
        )
        print(
            "Line-art preservation applied: "
            f"strength={a.line_art_strength:.2f}, "
            f"radius={a.line_art_radius_mm:.2f} mm"
        )
    if a.tone_map == 'autocontrast':
        canvas = ImageOps.autocontrast(canvas, cutoff=1)
    elif a.tone_map == 'equalize':
        canvas = ImageOps.equalize(canvas)
    if a.brightness != 1:
        canvas = ImageEnhance.Brightness(canvas).enhance(a.brightness)
    if a.contrast != 1:
        canvas = ImageEnhance.Contrast(canvas).enhance(a.contrast)
    if a.gamma != 1:
        pixels = np.asarray(canvas,dtype=np.float64)/255.
        canvas = Image.fromarray(np.uint8(np.clip(np.power(pixels,1./a.gamma)*255,0,255).round()),'L')
    if a.denoise_mm > 0 or a.denoise:
        kernel = 2*max(1, round(a.denoise_mm/(2*pitch)))+1 if a.denoise_mm else a.denoise
        canvas = canvas.filter(ImageFilter.MedianFilter(kernel))
    if a.posterize_levels:
        p = np.asarray(canvas, dtype=np.float64)/255.
        canvas = Image.fromarray(np.uint8(np.round(np.round(p*(a.posterize_levels-1))
                                                    *255/(a.posterize_levels-1))), 'L')
    if a.sharpen > 0:
        radius = a.sharpen_radius_mm/pitch if a.sharpen_radius_mm else a.sharpen_radius
        canvas = canvas.filter(ImageFilter.UnsharpMask(radius=radius,
                                                      percent=round(100*a.sharpen), threshold=3))
    if a.threshold is not None:
        canvas = canvas.point(lambda v: 255 if v/255 >= a.threshold else 0)

    if a.text_box is not None:
        canvas = replace_text(canvas,a,out)
    if a.text_regions == "auto":

        detected = auto_detect_text_regions(
            source_image=ocr_source,
            canvas=canvas,
            fit=a.fit,
            output_dir=out,
            width_mm=a.width_mm,
            height_mm=a.height_mm,
            detect_mode=a.text_detect_mode,
            lang=a.ocr_lang,
            scale=a.ocr_scale,
            detect_confidence=a.ocr_detect_confidence,
            apply_confidence=a.ocr_apply_confidence,
            replace_confidence=a.text_replace_confidence,
            heuristic_darkness=a.text_detect_darkness,
            heuristic_min_width_mm=a.text_detect_min_width_mm,
            heuristic_min_height_mm=a.text_detect_min_height_mm,
            heuristic_max_height_mm=a.text_detect_max_height_mm,
            heuristic_debug_path=(
                out / "text_like_mask.png"
                if a.text_detect_debug else None
            ),
        )

        if a.text_auto_apply:

            for region in detected:
                local_args = copy.copy(a)

                local_args.text_box = region["box"]
                local_args.block_text = region["text"]
                local_args.ocr_block_text = False
                local_args.text_color = region["text_color"]

                try:
                    canvas = replace_text(
                        canvas,
                        local_args,
                        out
                    )
                except ValueError as exc:
                    print(
                        f"WARNING: skipped {region['text']!r}: {exc}"
                    )

        else:
            print(
                "Text regions detected but not redrawn. "
                "Use --text-auto-apply to enable replacement."
            )

    elif a.text_regions is not None:
        canvas = replace_multiple_text_regions(
            canvas,
            a,
            out,
            a.text_regions
        )


    # 2. Optionally remove tiny isolated details.
    if a.simplify_min_feature_mm is not None:
        canvas = simplify_for_projection(
            canvas,
            pitch_mm=pitch,
            min_feature_mm=a.simplify_min_feature_mm,
            ink=a.ink,
            threshold=a.feature_threshold,
            fill_small_holes=a.simplify_fill_small_holes,
            bridge_gap_mm=a.simplify_bridge_gap_mm,
            debug_path=(
                out / "simplification_changes.png"
                if a.simplify_debug else None
            ),
        )

    # 3. Optionally thicken thin surviving strokes.
    if a.adaptive_stroke_mm is not None:
        canvas = adaptive_stroke_thicken(
            canvas,
            pitch_mm=pitch,
            min_width_mm=a.adaptive_stroke_mm,
            ink=a.ink,
            threshold=a.feature_threshold,
            min_component_mm2=a.stroke_min_component_mm2,
            debug_path=(
                out / "adaptive_stroke_added.png"
                if a.stroke_debug else None
            ),
        )
    # In this canvas the horizontal and vertical pixel pitch are approximately equal.
    if a.thicken_mm > 0:
        radius = max(1, round(a.thicken_mm/(2*pitch)))
        kernel = 2*radius+1
        canvas = canvas.filter(ImageFilter.MinFilter(kernel) if a.ink == 'dark'
                               else ImageFilter.MaxFilter(kernel))
        print(f'Thickening {a.ink} features: kernel={kernel} px (~{2*radius*pitch:.3f} mm increase)')

    report = None
    if a.min_feature_mm is not None:
        report = feature_warning(canvas,a.feature_threshold,a.min_feature_mm,a.ink,pitch,
                                 content_bbox=content_bbox)
        (out/'feature_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

    # N x N output is in normalized UV: spatial calibration uses width/height.
    normalized = canvas.resize((a.size,a.size),Image.Resampling.BILINEAR)
    brightness = np.asarray(normalized,dtype=np.float64)/255.
    density = a.floor + brightness
    normalized.save(out/'target_preview.png')
    with (out/'density.txt').open('w',encoding='utf-8') as f:
        f.write(f'{a.size}\n')
        for row in density[::-1]:
            f.write(' '.join(f'{v:.10g}' for v in row)+'\n')
    (out/'settings.json').write_text(json.dumps(vars(a),indent=2)+'\n',encoding='utf-8')
    print(f'Wrote {out/"density.txt"} and {out/"target_preview.png"}')
    print(f'OT grid: {a.size} x {a.size}; density min/max: {density.min():.4f}/{density.max():.4f}')
    print(f'Physical screen: {a.width_mm} x {a.height_mm} mm')
    if report is not None:
        print(f'Feature report: {out/"feature_report.json"}')


if __name__ == '__main__':
    main()
