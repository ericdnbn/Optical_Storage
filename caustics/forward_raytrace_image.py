#!/usr/bin/env python3
"""Forward ray trace of the existing triangulated fused-silica plate.

Assumptions: normally incident parallel rays, flat entrance, single index,
no scattering, wave optics, solar angular spread, or Fresnel reflection.
Reads the SAME density.txt that was used for the optimization.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def read_mesh(path):
    vertices, faces = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('v '):
                vertices.append([float(v) for v in line.split()[1:4]])
            elif line.startswith('f '):
                faces.append([int(v.split('/')[0]) - 1 for v in line.split()[1:4]])
    if not vertices or not faces:
        raise ValueError(f'Missing OBJ vertices/triangles: {path}')
    # Our exporter writes millimeters; convert to meters.
    return np.array(vertices, dtype=float)*1e-3, np.array(faces, dtype=np.int64)


def read_density(path):
    with open(path, encoding='utf-8') as f:
        n = int(f.readline().strip())
        vals = np.fromstring(f.read(), sep=' ')
    if n < 16 or vals.size != n*n or not np.all(np.isfinite(vals)) or np.any(vals <= 0):
        raise ValueError('Expected first line N followed by N*N positive densities')
    return vals.reshape(n, n) # bottom-up; matches screen histogram


def to_pixels(density, pixels):
    return np.asarray(Image.fromarray(density.astype('float32'))
                      .resize((pixels, pixels), Image.Resampling.BILINEAR), dtype=float)


def smooth(a, sigma_px):
    if sigma_px <= 0:
        return a
    # Gaussian smoothing in NumPy: unlike PIL GaussianBlur this works on
    # floating-point probability images, without 8-bit quantization.
    radius = max(1, int(np.ceil(3 * sigma_px)))
    k = np.arange(-radius, radius + 1, dtype=float)
    weights = np.exp(-0.5*(k / sigma_px)**2)
    weights /= weights.sum()
    height, width = a.shape
    padded = np.pad(a, ((0, 0), (radius, radius)), mode='reflect')
    xblur = sum(w*padded[:, j:j+width] for j, w in enumerate(weights))
    padded = np.pad(xblur, ((radius, radius), (0, 0)), mode='reflect')
    return sum(w*padded[j:j+height, :] for j, w in enumerate(weights))



def quality_diagnostics(observed, target):
    """Independent native-detector metrics at several spatial scales.

    Pearson values near 1 at large blur indicate coarse shape agreement;
    unsmoothed and high-pass correlations are more sensitive to ray noise.
    """
    def pearson(x, y):
        xx = np.asarray(x, dtype=float).ravel()
        yy = np.asarray(y, dtype=float).ravel()
        xx -= xx.mean()
        yy -= yy.mean()
        den = np.linalg.norm(xx) * np.linalg.norm(yy)
        return float(np.dot(xx, yy) / den) if den > 1e-20 else None

    multiscale = {}
    for sigma in (0.0, 0.5, 1.5, 3.0):
        multiscale[str(sigma)] = pearson(smooth(observed, sigma), smooth(target, sigma))

    # Local structure score: reject slowly changing shading by subtracting
    # a broad Gaussian background. This is still not an optical MTF.
    obs05, tgt05 = smooth(observed, 0.5), smooth(target, 0.5)
    highpass = pearson(obs05 - smooth(obs05, 3.0),
                       tgt05 - smooth(tgt05, 3.0))
    gox, goy = np.gradient(obs05)
    gtx, gty = np.gradient(tgt05)
    edge = pearson(np.stack((gox, goy)), np.stack((gtx, gty)))
    # Additional UNSMOOTHED diagnostics used by high-ray-count refinement
    # validation; keep legacy 0.5px-smoothed metrics for backwards-compatible UI.
    raw_highpass = pearson(observed - smooth(observed, 3.0),
                           target - smooth(target, 3.0))
    raw_gox, raw_goy = np.gradient(observed)
    raw_gtx, raw_gty = np.gradient(target)
    raw_edge = pearson(np.stack((raw_gox, raw_goy)),
                       np.stack((raw_gtx, raw_gty)))
    return {
        'multiscale_correlation': multiscale,
        'highpass_correlation': highpass,
        'edge_correlation': edge,
        'highpass_correlation_raw': raw_highpass,
        'edge_correlation_raw': raw_edge,
        'quality_note': ('Metrics use the selected detector histogram resolution. Raw edge/highpass '
                         'statistics have no pre-smoothing. Older edge/highpass '
                         'statistics retain 0.5px smoothing for compatibility. '
                         'Ray noise still affects both; high scores do not '
                         'guarantee legible text or sunlight performance.'),
    }


def file_digest(path):
    """Record input provenance so the UI can verify a specific run."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_clean_images(args, image_counts, target_density, metrics):
    """Export clean, axis-free rasters; scientific plotting stays unchanged.

    The PNGs are display products. Image statistics are calculated above
    using the unchanged historical 256-pixel comparison pipeline.
    """
    folder = Path(args.raw_output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    n = args.image_pixels
    # Counts were accumulated incrementally; never store all ray hits.
    observed = image_counts / max(image_counts.sum(), 1)
    target = to_pixels(target_density, n)
    target = target / max(target.sum(), np.finfo(float).eps)

    # Match the physical smoothing bandwidth of the metric grid, so the
    # display looks consistent at 512, 768, etc. Higher resolution does
    # not create optical detail; it makes the screen raster sharper.
    sigma = args.smooth_px * (n / args.pixels)
    proj = smooth(observed, sigma)
    ref = smooth(target, sigma)
    proj /= max(proj.sum(), np.finfo(float).eps)
    ref /= max(ref.sum(), np.finfo(float).eps)

    # Shared exposure is deliberate: independent autoscaling would conceal
    # physically meaningful differences between predicted and target light.
    # Diagnostics reuse the baseline exposure (computed from the same target
    # density at 1.5px smoothing), so differences in appearance are not
    # accidentally caused by individual automatic brightness rescaling.
    exposure_sigma_px = (args.exposure_smoothing_px if args.exposure_smoothing_px is not None
                         else args.smooth_px) * (n / args.pixels)
    exposure_ref = smooth(target, exposure_sigma_px)
    exposure_ref /= max(exposure_ref.sum(), np.finfo(float).eps)
    exposure = float(np.percentile(exposure_ref, 99.5))
    if not np.isfinite(exposure) or exposure <= 0:
        exposure = float(max(ref.max(), proj.max(), 1e-10))

    def grayscale(array, scale=exposure):
        # histogram2d returns lower-left origin; PNGs are top-left origin.
        vals = np.rint(255 * np.clip(array / scale, 0, 1)).astype(np.uint8)
        return Image.fromarray(np.flipud(vals), mode='L')

    grayscale(proj).save(folder / 'projection.png')
    grayscale(ref).save(folder / 'target_irradiance.png')
    # Difference is separately normalized for visibility; not an absolute
    # brightness comparison. The metric TV distance is provided separately.
    delta = np.abs(proj - ref)
    diff_max = float(np.percentile(delta, 99.5))
    grayscale(delta, max(diff_max, 1e-10)).save(folder / 'difference.png')

    metrics.update({
        'display_pixels': n,
        'display_smoothing_px': sigma,
        'display_exposure': exposure,
        'display_exposure_reference_smoothing_px': exposure_sigma_px,
        'display_difference_exposure': diff_max,
        'note': ('Target irradiance is floor-adjusted density; the saved '
                 'prepared-target PNG is served directly by Rune Studio. '
                 'Projection and reference use a shared linear exposure.'),
        'density_sha256': file_digest(args.density),
        'surface_obj_sha256': file_digest(args.surface),
        'plate_obj_sha256': file_digest(args.plate),
    })
    (folder / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    print(f'Saved standalone projection, irradiance reference, difference, and metrics in {folder}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surface', required=True)
    p.add_argument('--plate', required=True)
    p.add_argument('--density', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--rays', type=int, default=10000000)
    p.add_argument('--ray-batch-size', type=int, default=200000, help='Maximum rays held in memory at once')
    p.add_argument('--pixels', type=int, default=256)
    p.add_argument('--smooth-px', type=float, default=0.0)
    p.add_argument('--distance', type=float, default=1.5)
    p.add_argument('--width-mm', type=float, default=63.5)
    p.add_argument('--height-mm', type=float, default=88.9)
    p.add_argument('--n-glass', type=float, default=1.4585)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--counts-npy', type=Path, default=None,
                   help='Optional raw unsmoothed metric histogram for renderer comparisons')
    p.add_argument('--raw-output-dir', default=None, help='Optional clean PNG + metrics exports for Rune Studio')
    p.add_argument('--image-pixels', type=int, default=512, help='Resolution of clean PNGs; does not change comparison metrics')
    p.add_argument('--exposure-smoothing-px', type=float, default=None, help='Optional canonical smoothing for display exposure, e.g. 1.5')
    a = p.parse_args()
    if not 1000 <= a.rays <= 1_000_000_000 or not 1000 <= a.ray_batch_size <= 1_000_000 or a.pixels < 16 or a.n_glass <= 1 or a.distance <= 0 or a.smooth_px < 0 or (a.exposure_smoothing_px is not None and a.exposure_smoothing_px < 0) or not 128 <= a.image_pixels <= 2048:
        p.error('Invalid rays, batch size, pixels, distance, refractive index or smoothing')

    surface_v, surface_f = read_mesh(a.surface)
    plate_v, plate_f = read_mesh(a.plate)
    nv, nf = len(surface_v), len(surface_f)
    # Our exporter emits top and bottom facets alternately before the collar.
    top_faces = plate_f[:2*nf:2]
    if len(plate_v) < 2*nv or not np.array_equal(top_faces, surface_f):
        raise ValueError('Plate top triangles do not match surface OBJ')
    if not np.allclose(plate_v[:nv, :2], surface_v[:, :2], atol=1e-9, rtol=0):
        raise ValueError('Plate and surface XY coordinates do not match')
    triangles = plate_v[:nv][surface_f]
    cr = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    area = 0.5*cr[:, 2]
    if np.any(area <= 0):
        raise ValueError('Folded or degenerate XY facets')
    normals = cr/np.linalg.norm(cr, axis=1)[:, None]

    # A ray is a numerical sample, not a photon. Trace in bounded-memory
    # batches so requesting 100 million or 1 billion rays cannot allocate
    # huge per-ray arrays. Triangle probabilities are prepared just once.
    batch_size = a.ray_batch_size
    rng = np.random.default_rng(a.seed)
    cumulative_area = np.cumsum(area, dtype=np.float64)
    cumulative_area /= cumulative_area[-1]
    cumulative_area[-1] = 1.0

    xe = np.linspace(0, a.width_mm*1e-3, a.pixels+1)
    ye = np.linspace(0, a.height_mm*1e-3, a.pixels+1)
    counts_metric = np.zeros((a.pixels, a.pixels), dtype=np.float64)
    if a.raw_output_dir:
        w = a.image_pixels
        display_x = np.linspace(xe[0], xe[-1], w+1)
        display_y = np.linspace(ye[0], ye[-1], w+1)
        counts_display = np.zeros((w, w), dtype=np.float64)
    else:
        counts_display = None

    valid_total = 0
    on_screen_total = 0
    processed = 0
    progress_step = max(batch_size, a.rays // 20)
    next_progress = progress_step
    while processed < a.rays:
        count = min(batch_size, a.rays - processed)
        # Precomputed CDF avoids rebuilding the triangle probability
        # distribution in every batch.
        ids = np.searchsorted(cumulative_area, rng.random(count), side='right')
        np.minimum(ids, len(triangles)-1, out=ids)
        r = np.sqrt(rng.random(count))
        s = rng.random(count)
        v0, v1, v2 = triangles[ids, 0], triangles[ids, 1], triangles[ids, 2]
        hit = (1-r)[:, None]*v0 + (r*(1-s))[:, None]*v1 + (r*s)[:, None]*v2
        norm = normals[ids]

        # Same Snell law and geometry as the historical all-at-once tracer.
        ci = norm[:, 2]
        tangential = -ci[:, None]*norm
        tangential[:, 2] += 1.0
        eta = a.n_glass
        k = 1.0 - eta**2*np.einsum('ij,ij->i', tangential, tangential)
        valid = (k >= 0) & (ci > 0) & (hit[:, 2] < a.distance)
        d = np.zeros_like(hit)
        d[valid] = eta*tangential[valid] + np.sqrt(k[valid])[:, None]*norm[valid]
        valid &= d[:, 2] > 0
        valid_total += int(np.count_nonzero(valid))
        if np.any(valid):
            hit_v = hit[valid]
            d_v = d[valid]
            screen = hit_v + ((a.distance - hit_v[:, 2])/d_v[:, 2])[:, None]*d_v
            # Both dimensions of the detector aperture must be in bounds.
            inside = ((screen[:, 0] >= xe[0]) & (screen[:, 0] <= xe[-1]) &
                      (screen[:, 1] >= ye[0]) & (screen[:, 1] <= ye[-1]))
            on_screen_total += int(np.count_nonzero(inside))
            if np.any(inside):
                xy = screen[inside]
                counts_metric += np.histogram2d(xy[:, 1], xy[:, 0],
                                                bins=(ye, xe))[0]
                if counts_display is not None:
                    counts_display += np.histogram2d(xy[:, 1], xy[:, 0],
                                                     bins=(display_y, display_x))[0]
        processed += count
        if processed >= next_progress or processed == a.rays:
            print(f'Ray trace progress: {processed:,}/{a.rays:,} '
                  f'({100*processed/a.rays:.1f}%)', flush=True)
            next_progress = processed + progress_step

    if on_screen_total == 0:
        raise RuntimeError('No refracted rays reached the detector')
    if int(counts_metric.sum()) != on_screen_total or (counts_display is not None and int(counts_display.sum()) != on_screen_total):
        raise RuntimeError('Ray histogram accounting mismatch')
    if a.counts_npy is not None:
        a.counts_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(a.counts_npy, counts_metric)
    observed = counts_metric / max(counts_metric.sum(), 1)
    valid_fraction = valid_total / a.rays
    screen_fraction = on_screen_total / a.rays
    source_density = read_density(a.density)
    target = to_pixels(source_density, a.pixels)
    target = target / target.sum()
    observed_s = smooth(observed, a.smooth_px)
    target_s = smooth(target, a.smooth_px)
    observed_s /= observed_s.sum()
    target_s /= target_s.sum()
    corr = float(np.corrcoef(observed_s.ravel(), target_s.ravel())[0, 1])
    tv = float(0.5*np.abs(observed_s-target_s).sum())

    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    extent = (0, a.width_mm, 0, a.height_mm)
    vmax = max(np.percentile(target_s, 99.8), np.percentile(observed_s, 99.8))
    axes[0].imshow(target_s, origin='lower', extent=extent, vmin=0, vmax=vmax)
    axes[0].set_title('Target image')
    axes[1].imshow(observed_s, origin='lower', extent=extent, vmin=0, vmax=vmax)
    axes[1].set_title('Ray-traced projection')
    axes[2].imshow(np.abs(target_s-observed_s), origin='lower', extent=extent)
    axes[2].set_title(f'Absolute error; 2D r={corr:.3f}')
    for ax in axes:
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f'Valid refracted rays: {valid_fraction:.1%}')
    print(f'Fraction landing within screen: {screen_fraction:.1%}')
    print(f'2D irradiance correlation (smoothed {a.smooth_px} px): {corr:.4f}')
    print(f'Total variation distance in image: {tv:.4f} (0=exact, 1=disjoint)')
    if a.raw_output_dir:
        metrics = {
            **quality_diagnostics(observed, target),
            'correlation': corr,
            'total_variation_distance': tv,
            'valid_ray_fraction': float(valid_fraction),
            'screen_ray_fraction': float(screen_fraction),
            'rays': a.rays,
            'metric_pixels': a.pixels,
            'metric_smoothing_px': a.smooth_px,
            'projection_distance_m': a.distance,
            'width_mm': a.width_mm,
            'height_mm': a.height_mm,
            'n_glass': a.n_glass,
            'seed': a.seed,
            'ray_batch_size': a.ray_batch_size,
        }
        write_clean_images(a, counts_display, source_density, metrics)
    print(f'Saved {output}')
    print('Model: collimated rays, flat entrance, faceted exit, no wave or solar blur')


if __name__ == '__main__':
    main()
