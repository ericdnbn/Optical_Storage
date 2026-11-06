
#!/usr/bin/env python3
"""Forward ray trace of the existing triangulated fused-silica plate.

Assumptions: normally incident parallel rays, flat entrance, single index,
no scattering, wave optics, solar angular spread, or Fresnel reflection.
Reads the SAME density.txt that was used for the optimization.
"""
import argparse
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surface', required=True)
    p.add_argument('--plate', required=True)
    p.add_argument('--density', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--rays', type=int, default=1000000)
    p.add_argument('--pixels', type=int, default=256)
    p.add_argument('--smooth-px', type=float, default=1.5)
    p.add_argument('--distance', type=float, default=1.5)
    p.add_argument('--width-mm', type=float, default=63.5)
    p.add_argument('--height-mm', type=float, default=88.9)
    p.add_argument('--n-glass', type=float, default=1.4585)
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    if a.rays < 1000 or a.pixels < 16 or a.n_glass <= 1 or a.distance <= 0 or a.smooth_px < 0:
        p.error('Invalid rays, pixels, distance, refractive index or smoothing')

    surface_v, surface_f = read_mesh(a.surface)
    plate_v, plate_f = read_mesh(a.plate)
    nv, nf = len(surface_v), len(surface_f)
    # Our exporter emits top and bottom facets alternately before the collar.
    top_faces = plate_f[:2*nf:2]
    if len(plate_v) < 2*nv or not np.array_equal(top_faces, surface_f):
        raise ValueError('Plate top triangles do not match surface OBJ')
    triangles = plate_v[:nv][surface_f]
    cr = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    area = 0.5*cr[:, 2]
    if np.any(area <= 0):
        raise ValueError('Folded or degenerate XY facets')
    normals = cr/np.linalg.norm(cr, axis=1)[:, None]

    rng = np.random.default_rng(a.seed)
    ids = rng.choice(len(triangles), a.rays, p=area/area.sum())
    r = np.sqrt(rng.random(a.rays))
    s = rng.random(a.rays)
    v0, v1, v2 = triangles[ids, 0], triangles[ids, 1], triangles[ids, 2]
    hit = (1-r)[:, None]*v0 + (r*(1-s))[:, None]*v1 + (r*s)[:, None]*v2
    norm = normals[ids]

    # Vector Snell: incident inside glass is +Z, normal points into air.
    ci = norm[:, 2]
    tangential = -ci[:, None]*norm
    tangential[:, 2] += 1.0
    eta = a.n_glass
    k = 1.0 - eta**2*np.einsum('ij,ij->i', tangential, tangential)
    valid = (k >= 0) & (ci > 0) & (hit[:, 2] < a.distance)
    d = np.zeros_like(hit)
    d[valid] = eta*tangential[valid] + np.sqrt(k[valid])[:, None]*norm[valid]
    valid &= d[:, 2] > 0
    screen = hit[valid] + ((a.distance - hit[valid, 2])/d[valid, 2])[:, None]*d[valid]

    xe = np.linspace(0, a.width_mm*1e-3, a.pixels+1)
    ye = np.linspace(0, a.height_mm*1e-3, a.pixels+1)
    observed, _, _ = np.histogram2d(screen[:, 1], screen[:, 0], bins=(ye, xe))
    target = to_pixels(read_density(a.density), a.pixels)
    observed = observed / max(observed.sum(), 1)
    target = target / target.sum()
    observed_s = smooth(observed, a.smooth_px)
    target_s = smooth(target, a.smooth_px)
    observed_s /= observed_s.sum()
    target_s /= target_s.sum()
    corr = float(np.corrcoef(observed_s.ravel(), target_s.ravel())[0, 1])
    tv = float(0.5*np.abs(observed_s-target_s).sum())
    valid_fraction = valid.mean()
    screen_fraction = np.sum((screen[:, 0] >= 0) & (screen[:, 0] <= xe[-1]) &
                             (screen[:, 1] >= 0) & (screen[:, 1] <= ye[-1]))/a.rays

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
    print(f'Saved {output}')
    print('Model: collimated rays, flat entrance, faceted exit, no wave or solar blur')


if __name__ == '__main__':
    main()
