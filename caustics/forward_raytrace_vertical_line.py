
#!/usr/bin/env python3
"""First-pass parallel-ray validation of Step 10 optimized caustic plate.

Requires numpy and matplotlib. Assumes a flat entrance face, collimated
normal incidence and triangle-faceted optical exit surface. Coordinates
in OBJ are millimeters; internal coordinates are converted to meters.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_obj(path):
    verts, faces = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('v '):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith('f '):
                faces.append([int(v.split('/')[0])-1 for v in line.split()[1:4]])
    if not verts or not faces:
        raise ValueError(f'No triangular mesh found in {path}')
    return np.array(verts, dtype=float) * 1e-3, np.array(faces, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface', default='build/vertical_line/optimized_surface.obj')
    parser.add_argument('--plate', default='build/vertical_line/optimized_plate.obj')
    parser.add_argument('--output', default='build/vertical_line/forward_raytrace.png')
    parser.add_argument('--rays', type=int, default=500000)
    parser.add_argument('--pixels', type=int, default=256)
    parser.add_argument('--distance', type=float, default=1.5,
                        help='Projection plane Z coordinate in meters, from flat entrance face')
    parser.add_argument('--width-mm', type=float, default=63.5)
    parser.add_argument('--height-mm', type=float, default=88.9)
    parser.add_argument('--n-glass', type=float, default=1.4585)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if args.rays < 100 or args.pixels < 16 or args.distance <= 0 or args.n_glass <= 1:
        parser.error('Invalid ray count, pixel count, distance or refractive index')

    surface_v, surface_f = load_obj(args.surface)
    plate_v, plate_f = load_obj(args.plate)
    n = len(surface_v)
    # The C++ exporter interleaves top and bottom triangles.
    # Every even-indexed face belongs to the optical top surface.
    optical_faces = plate_f[:2 * len(surface_f):2]

    if (
        len(plate_v) < 2 * n
        or len(optical_faces) != len(surface_f)
        or not np.array_equal(optical_faces, surface_f)
    ):
        raise ValueError(
            'Plate optical top face does not match surface OBJ'
        )
    # The plate exporter writes the optical top vertices first, using the
    # SAME triangle connectivity as the separate surface OBJ.
    v = plate_v[:n]
    tri = v[surface_f]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    projected_area = 0.5 * cross[:, 2]
    if np.any(projected_area <= 0):
        raise ValueError('Some optical facets are inverted or degenerate in XY')
    normals = cross / np.linalg.norm(cross, axis=1)[:, None]

    # Sample uniformly in XY projected optical aperture, so each ray
    # represents equal incoming power under uniform normal illumination.
    rng = np.random.default_rng(args.seed)
    selected = rng.choice(len(tri), args.rays, p=projected_area/projected_area.sum())
    r = np.sqrt(rng.random(args.rays))
    s = rng.random(args.rays)
    a, b, c = tri[selected, 0], tri[selected, 1], tri[selected, 2]
    hit = (1-r)[:, None]*a + (r*(1-s))[:, None]*b + (r*s)[:, None]*c
    normal = normals[selected]

    # Vector Snell's law for rays travelling from glass to air.
    # Incident direction = (0,0,+1); facet normal points glass -> air.
    cos_i = normal[:, 2]
    tangential = np.zeros_like(normal)
    tangential[:, 2] = 1.0
    tangential -= cos_i[:, None] * normal
    eta = args.n_glass  # n_glass / n_air
    k = 1.0 - eta**2 * np.einsum('ij,ij->i', tangential, tangential)
    valid = (k >= 0) & (cos_i > 0) & (hit[:, 2] < args.distance)
    d = np.zeros_like(hit)
    d[valid] = (eta*tangential[valid]
                + np.sqrt(k[valid])[:, None]*normal[valid])
    valid &= d[:, 2] > 0
    p_screen = hit[valid] + ((args.distance-hit[valid, 2])/d[valid, 2])[:, None]*d[valid]

    width = args.width_mm * 1e-3
    height = args.height_mm * 1e-3
    x_edges = np.linspace(0, width, args.pixels + 1)
    y_edges = np.linspace(0, height, args.pixels + 1)
    observed, _, _ = np.histogram2d(p_screen[:, 1], p_screen[:, 0],
                                    bins=(y_edges, x_edges))

    xmid = (x_edges[:-1]+x_edges[1:])/(2*width)
    desired_profile = 0.06 + np.exp(-0.5*((xmid-0.5)/0.045)**2)
    target = np.broadcast_to(desired_profile, observed.shape)
    # Compare normalized distributions on the nominal physical screen.
    normalized_observed = observed / max(observed.sum(), 1)
    normalized_target = target / target.sum()
    profile = normalized_observed.sum(axis=0)
    desired_profile_1d = normalized_target.sum(axis=0)
    corr = (np.corrcoef(profile, desired_profile_1d)[0, 1]
            if np.std(profile) > 0 else float('nan'))
    on_screen = observed.sum()/args.rays
    total_valid = valid.mean()
    band = (xmid >= 0.5-0.045*2) & (xmid <= 0.5+0.045*2)
    band_frac = profile[band].sum()
    target_band_frac = desired_profile_1d[band].sum()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    extent = (0, args.width_mm, 0, args.height_mm)
    axs[0].imshow(normalized_target, origin='lower', extent=extent, aspect='auto')
    axs[0].set_title('Target irradiance (normalized)')
    axs[1].imshow(normalized_observed, origin='lower', extent=extent, aspect='auto')
    axs[1].set_title('Forward ray trace (collimated)')
    for ax in axs[:2]:
        ax.set_xlabel('X on screen (mm)')
        ax.set_ylabel('Y on screen (mm)')
    axs[2].plot(xmid*args.width_mm, desired_profile_1d, label='Target')
    axs[2].plot(xmid*args.width_mm, profile, label='Ray trace', alpha=0.8)
    axs[2].set(xlabel='X on screen (mm)', ylabel='Normalized integrated power',
               title=f'X profile; correlation={corr:.3f}')
    axs[2].legend()
    fig.savefig(output, dpi=170)
    plt.close(fig)
    print(f'Rays launched: {args.rays:,}')
    print(f'Valid refracted rays: {total_valid:.1%}')
    print(f'Fraction landing in screen bounds: {on_screen:.1%}')
    print(f'Horizontal profile correlation to target: {corr:.4f}')
    print(f'Power in +/- 2 sigma target band: {band_frac:.1%} (target {target_band_frac:.1%})')
    print(f'Saved forward ray-trace comparison: {output}')
    print('Assumptions: parallel +Z illumination, monochromatic index, '
          'piecewise planar facets, no Fresnel loss, diffraction or solar angular spread.')


if __name__ == '__main__':
    main()
