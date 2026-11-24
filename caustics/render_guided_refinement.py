#!/usr/bin/env python3
"""Experimental rendering-guided refinement of a Rune Studio optical surface.

This is an optional, conservative *second stage* after the existing OT/Ceres solve.
A deterministic differentiable triangle-ray splat is optimized with PyTorch;
a completely independent Monte Carlo ray tracer is used for held-out validation.

The source optimized_surface.obj and optimized_plate.obj are NEVER modified.
All candidate geometry and acceptance results go to --output-dir.

Limitations: geometric optics only; differentiable bilinear detector splats are a
surrogate, not a wave-optics renderer or a reproduction of published systems.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from adaptive_refinement_optimizer import check_gradients, minimize_adaptive
from refinement_quality import quality_from_checks

import numpy as np
from PIL import Image


def read_mesh(path: Path):
    vertices, faces = [], []
    with path.open(encoding="utf-8") as src:
        for line in src:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                parts = line.split()[1:]
                if len(parts) != 3:
                    raise ValueError("Only triangle OBJ meshes are supported")
                faces.append([int(x.split("/")[0]) - 1 for x in parts])
    if not vertices or not faces:
        raise ValueError(f"No mesh vertices or triangles in {path}")
    return np.asarray(vertices, dtype=np.float64) * 1e-3, np.asarray(faces, dtype=np.int64)


def initialize_from_saved_surface(torch, parameters, corrected, original_surface, original_plate_top, starting_surface,
                                  faces, start_faces, columns, rows, max_delta_um):
    """Invert the full-grid tanh parameterization at a saved candidate.

    The *original* plate is always the physical reference and the displacement
    bound is never reset by a continuation. Only full-grid correction mode can
    exactly represent an arbitrary saved candidate; never approximate a parent
    surface with a coarse control grid and call it a continuation.
    """
    if parameters.numel() != columns * rows:
        raise ValueError('Continuation requires FULL (each vertex) correction detail')
    if original_surface.shape != starting_surface.shape or not np.array_equal(faces, start_faces):
        raise ValueError('Starting candidate mesh topology differs from the original run')
    if not np.allclose(original_surface[:, :2], starting_surface[:, :2], atol=1e-10, rtol=0):
        raise ValueError('Starting candidate XY coordinates differ from the original run; height-only refinement cannot continue it')
    displacement = starting_surface[:, 2] - original_surface[:, 2]
    if not np.isfinite(displacement).all():
        raise ValueError('Starting candidate has invalid vertex heights')
    expected = original_plate_top + displacement
    if abs(float(expected.min() - original_plate_top.min())) > 5e-10:
        raise ValueError('Starting candidate has a different plate height datum; continuation would alter its geometry')
    yy, xx = np.indices((rows, columns))
    mask = (np.minimum(yy, rows - 1 - yy).clip(0, 2) / 2 *
            np.minimum(xx, columns - 1 - xx).clip(0, 2) / 2).reshape(-1)
    bound = max_delta_um * 1e-6 * mask
    # Trust bounds remain relative to the original OT/Ceres surface, not the
    # selected parent. A parent beyond them must fail with a clear instruction.
    if np.any(np.abs(displacement) > bound + 5e-11):
        required = float(np.max(np.abs(displacement[mask > 0]) / mask[mask > 0]) * 1e6) if np.any(mask > 0) else 0.
        raise ValueError(f'Saved candidate exceeds the original-surface height correction limit; choose max height correction greater than {required:.5g} µm (within the 30 µm cap)')
    if np.any((mask == 0) & (np.abs(displacement) > 5e-11)):
        raise ValueError('Starting candidate changes anchored boundary heights')
    values = np.zeros_like(displacement)
    interior = mask > 0
    values[interior] = np.arctanh(np.clip(displacement[interior] / bound[interior], -1+1e-9, 1-1e-9))
    with torch.no_grad():
        parameters.copy_(torch.as_tensor(values.reshape(parameters.shape), dtype=parameters.dtype))
        actual = corrected().cpu().numpy()
    error_m = float(np.max(np.abs(actual - expected)))
    if error_m > 5e-10:
        raise ValueError(f'Could not restore saved candidate exactly (max Z mismatch {error_m*1e6:.5g} µm); no optimization was started')
    return error_m


def read_density(path: Path):
    with path.open(encoding="utf-8") as src:
        n = int(src.readline())
        data = np.fromstring(src.read(), sep=" ")
    if n < 16 or data.size != n*n or not np.all(np.isfinite(data)) or np.any(data <= 0):
        raise ValueError("Invalid square target density")
    return data.reshape(n, n)


def write_obj(path: Path, vertices_m: np.ndarray, faces: np.ndarray):
    # The OBJ format used by the existing Rune Studio exporter uses millimeters.
    with path.open("w", encoding="utf-8") as out:
        out.write("# Rune Studio refinement; units: mm\n")
        for v in vertices_m * 1000.0:
            out.write(f"v {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}\n")
        for f in faces + 1:
            out.write(f"f {f[0]} {f[1]} {f[2]}\n")


def write_stl(path: Path, vertices_m: np.ndarray, faces: np.ndarray):
    import struct
    with path.open("wb") as out:
        out.write(b"Rune Studio refined solid".ljust(80, b"\0"))
        out.write(struct.pack("<I", len(faces)))
        # Stream triangles in batches. Geometry must be manifold; topology is
        # copied unchanged from the validated original plate.
        for start in range(0, len(faces), 8192):
            f = faces[start:start+8192]
            v = vertices_m[f] * 1000.0
            cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            norms = np.linalg.norm(cross, axis=1)
            if np.any(norms <= 0) or not np.all(np.isfinite(norms)):
                raise ValueError("Degenerate refined solid triangle")
            normal = cross / norms[:, None]
            rec = np.zeros(len(f), dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]))
            rec['n'] = normal
            rec['v'] = v
            out.write(rec.tobytes())


def export_candidate(original_surface, original_plate, z_new, folder, columns, rows, backing_m=0.003):
    surface_vertices, faces = read_mesh(original_surface)
    plate_vertices, plate_faces = read_mesh(original_plate)
    count = len(surface_vertices)
    if count != columns*rows or len(plate_vertices) < 2*count:
        raise ValueError("Surface/plate vertex layout does not match selected dimensions")
    if len(plate_faces) < 2*len(faces) or not np.array_equal(plate_faces[:2*len(faces):2], faces):
        raise ValueError("Plate top triangles do not match source surface")
    if z_new.shape != (count,) or not np.all(np.isfinite(z_new)):
        raise ValueError("Refined heights contain invalid values")
    surface_vertices[:, 2] = z_new
    new_sag = float(z_new.max() - z_new.min())
    plate_vertices[:count, 2] = backing_m + (z_new - z_new.min())
    # The original plate includes an optional outer collar. Its top perimeter
    # vertices are located immediately after the 2*N optical vertices.
    perimeter = 2*(columns + rows)-4
    extra = len(plate_vertices) - 2*count
    if extra not in (0, 2*perimeter):
        raise ValueError("Unexpected plate collar layout: cannot safely export refined solid")
    if extra:
        # The collar is lower than or level with the designed optical face.
        # Keep it at the minimum optical height so surface relief is exposed.
        plate_vertices[2*count:2*count+perimeter, 2] = backing_m
    # Flat backing and sidewalls are unchanged; top optical relief is updated.
    folder.mkdir(parents=True, exist_ok=True)
    write_obj(folder / "refined_surface.obj", surface_vertices, faces)
    write_obj(folder / "refined_plate.obj", plate_vertices, plate_faces)
    write_stl(folder / "refined_plate.stl", plate_vertices, plate_faces)
    return {"surface_relief_mm": new_sag*1000, "minimum_backing_mm": backing_m*1000}


def safe_corr(x, y):
    a = np.asarray(x, float).ravel(); b = np.asarray(y, float).ravel()
    a -= a.mean(); b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a.dot(b) / denom) if denom > 1e-18 else 0.0


def correction_grid_shape(args):
    """Explicit capacity choices, never silently downsample full vertex mode."""
    if args.control_columns is not None or args.control_rows is not None:
        if args.control_columns is None or args.control_rows is None:
            raise ValueError('Specify both custom correction-grid dimensions')
        return args.control_rows, args.control_columns
    if args.correction_mode == 'coarse':
        return min(args.rows, 44), min(args.columns, 32)
    if args.correction_mode == 'fine':
        return (args.rows+1)//2, (args.columns+1)//2
    return args.rows, args.columns


def build_refiner(args, original_v, faces, density, plate_top_z):
    """Differentiable ideal geometric-optics renderer with all-face quadrature.

    Ray hits are deposited by bilinear splatting, not Gaussian-filtered.
    Checkpointed batches trade extra arithmetic for bounded intermediate RAM.
    The same sampled positions are used for *every* gradient step.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    torch.manual_seed(args.seed)
    dt = torch.float64 if getattr(args, "precision", "float64") == "float64" else torch.float32
    npx = args.detector_pixels
    if len(original_v) != args.rows*args.columns:
        raise ValueError('Surface vertex count does not match configured rows and columns')
    if not np.all(np.isfinite(original_v)) or not np.all(np.isfinite(plate_top_z)):
        raise ValueError('Nonfinite geometry')
    rng = np.random.default_rng(args.seed)
    if args.face_samples:
        selected = np.sort(rng.choice(len(faces), min(args.face_samples, len(faces)), replace=False))
    else:
        selected = np.arange(len(faces), dtype=np.int64)
    face_index = torch.as_tensor(faces[selected], dtype=torch.long)
    # Stable global face identifiers vary the deterministic quadrature within
    # each facet, preventing a single repeated intra-triangle sampling stencil.
    selected_index = torch.as_tensor(selected, dtype=dt)
    xy = torch.as_tensor(original_v[:, :2], dtype=dt)
    base_z = torch.as_tensor(plate_top_z, dtype=dt)
    target_np = np.asarray(Image.fromarray(density.astype('float32')).resize(
        (npx, npx), Image.Resampling.BILINEAR), dtype=np.float32)
    target = torch.tensor(target_np, dtype=dt).reshape(1, 1, npx, npx)
    target = target / target.sum().clamp_min(1e-20) * target.numel()
    ch, cw = correction_grid_shape(args)
    params = torch.nn.Parameter(torch.zeros((1, 1, ch, cw), dtype=dt))

    # Only the outer two rows/columns are anchored to preserve the rim. The
    # older sin^2 mask attenuated corrections across the *whole* surface.
    xx = torch.arange(args.columns, dtype=dt)
    yy = torch.arange(args.rows, dtype=dt)
    edge_x = torch.minimum(xx, args.columns-1-xx).clamp(0, 2) / 2
    edge_y = torch.minimum(yy, args.rows-1-yy).clamp(0, 2) / 2
    edge_mask = (edge_y[:, None] * edge_x[None, :]).reshape(-1)
    max_delta_m = args.max_delta_um * 1e-6

    def correction():
        if (ch, cw) == (args.rows, args.columns):
            values = params.reshape(-1)
        else:
            values = F.interpolate(params, (args.rows, args.columns),
                                   mode='bilinear', align_corners=True).reshape(-1)
        return max_delta_m * torch.tanh(values) * edge_mask

    def corrected():
        # Preserve the plate's reference minimum Z: export_candidate() also
        # normalizes the minimum height to the 3-mm backing plane.
        trial = base_z + correction()
        return trial - (trial.amin() - base_z.amin())

    def one_face_batch(z, ids, global_ids):
        # Flat entry face, incident +Z; refract from silica to air.
        triangle = torch.cat((xy[ids], z[ids, None]), dim=2)  # [faces,3,3]
        cross = torch.linalg.cross(triangle[:,1]-triangle[:,0],
                                   triangle[:,2]-triangle[:,0])
        normal = F.normalize(cross, dim=1, eps=1e-12)
        ci = normal[:,2]
        tangent = torch.tensor((0., 0., 1.), dtype=dt) - ci[:,None]*normal
        k = 1.0 - args.n_glass**2 * (tangent*tangent).sum(dim=1)
        ray_dir = args.n_glass*tangent + torch.sqrt(k.clamp_min(1e-8))[:,None]*normal
        forward_z = ray_dir[:,2]
        valid_face = (ci > 0) & (k >= 0) & (forward_z > 1e-5)

        # Deterministic, face-varying uniform-area samples. All face/sampling
        # combinations are repeated identically for each optimization step.
        s = args.samples_per_face
        sample_id = torch.arange(s, dtype=dt)[None, :]
        face_number = global_ids[:,None]
        u = torch.remainder((sample_id+.5)/s + face_number*0.7548776662466927 + args.seed*.0127, 1.)
        v = torch.remainder((sample_id+.5)*0.6180339887498949 + face_number*0.5698402909980532 + args.seed*.0311, 1.)
        root = u.clamp_min(1e-7).sqrt()
        bary = torch.stack((1-root, root*(1-v), root*v), dim=2)
        origins = torch.einsum('fsj,fjk->fsk', bary, triangle)
        project_t = (args.distance - origins[:,:,2]) / forward_z[:,None].clamp_min(1e-5)
        projected = origins + project_t[:,:,None]*ray_dir[:,None,:]
        u_screen = projected[:,:,0].reshape(-1)/args.width_m
        v_screen = projected[:,:,1].reshape(-1)/args.height_m
        valid = valid_face[:,None].expand(-1,s).reshape(-1)
        inside = valid & (u_screen >= 0) & (u_screen <= 1) & (v_screen >= 0) & (v_screen <= 1)

        # Bilinear detector deposition is a differentiable *numerical kernel*,
        # NOT physical Gaussian smoothing. It distributes each sample over up
        # to four adjacent pixels. At physical edges, clipped pixel indices
        # preserve energy for a ray that lands inside the detector.
        px = u_screen*npx - 0.5
        py = v_screen*npx - 0.5
        floor_x = torch.floor(px)
        floor_y = torch.floor(py)
        fx = (px-floor_x).clamp(0,1)
        fy = (py-floor_y).clamp(0,1)
        x0 = floor_x.long().clamp(0,npx-1); x1=(floor_x.long()+1).clamp(0,npx-1)
        y0 = floor_y.long().clamp(0,npx-1); y1=(floor_y.long()+1).clamp(0,npx-1)
        m = inside.to(dt)
        histogram = torch.zeros(npx*npx, dtype=dt)
        histogram = histogram.index_add(0, y0*npx+x0, (1-fx)*(1-fy)*m)
        histogram = histogram.index_add(0, y0*npx+x1, fx*(1-fy)*m)
        histogram = histogram.index_add(0, y1*npx+x0, (1-fx)*fy*m)
        histogram = histogram.index_add(0, y1*npx+x1, fx*fy*m)

        # Differentiable spill outside detector: unlike the old boolean
        # 1-fraction penalty, this produces gradients steering rays inward.
        # Distance is normalized by physical screen dimensions.
        penalty = (F.relu(-u_screen).square() + F.relu(u_screen-1).square() +
                   F.relu(-v_screen).square() + F.relu(v_screen-1).square())
        # Pseudo-Huber keeps gradients nonzero for even far off-screen rays
        # without the unbounded quadratic penalties of a very distant miss.
        penalty = (torch.sqrt(1.0 + penalty) - 1.0).sum()
        # Discourage invalid refraction as well (TIR, flipped normals).
        penalty = penalty + (F.relu(-k).square() + F.relu(.01-ci).square()).sum()*s
        return histogram, penalty, inside.to(dt).sum()

    def render(z):
        hist = torch.zeros(npx*npx, dtype=dt)
        capture_penalty = torch.zeros((), dtype=dt)
        total_inside = torch.zeros((), dtype=dt)
        for start in range(0,len(face_index), args.face_batch_size):
            stop = min(start+args.face_batch_size,len(face_index))
            ids = face_index[start:stop]
            global_ids = selected_index[start:stop]
            if args.checkpoint and torch.is_grad_enabled() and z.requires_grad:
                contribution = checkpoint(one_face_batch, z, ids, global_ids,
                                          use_reentrant=False)
            else:
                contribution = one_face_batch(z, ids, global_ids)
            hist = hist + contribution[0]
            capture_penalty = capture_penalty + contribution[1]
            total_inside = total_inside + contribution[2]
        count = len(selected)*args.samples_per_face
        return (hist.reshape(1,1,npx,npx)/count*(npx*npx),
                capture_penalty/count, total_inside/count)

    if args.training_sigma > 0:
        sigma = args.training_sigma
        radius = max(1,int(np.ceil(3*sigma)))
        coord = torch.arange(-radius,radius+1,dtype=dt)
        gauss = torch.exp(-.5*(coord/sigma)**2)
        gauss = gauss/gauss.sum()
        kernel = (gauss[:,None]*gauss[None,:]).reshape(1,1,2*radius+1,2*radius+1)
        def filt(x):
            return F.conv2d(F.pad(x,(radius,)*4,mode='reflect'),kernel)
    else:
        def filt(x):return x
    target_loss = filt(target)

    def objective(z):
        projected, capture_dist, fraction = render(z)
        pred = filt(projected)
        pixel = (pred-target_loss).square().mean()
        # Pixel derivatives scaled to physical x/y distances. A scalar factor
        # preserves intuitive edge-weight magnitudes without dependence on
        # detector pixel count (unlike unnormalized neighbor differences).
        reference_pitch = min(args.width_m, args.height_m) / npx
        multiplier_x = reference_pitch / (args.width_m/npx)
        multiplier_y = reference_pitch / (args.height_m/npx)
        dx = (pred[:,:,:,1:]-pred[:,:,:,:-1]) * multiplier_x
        tx = (target_loss[:,:,:,1:]-target_loss[:,:,:,:-1]) * multiplier_x
        dy = (pred[:,:,1:,:]-pred[:,:,:-1,:]) * multiplier_y
        ty = (target_loss[:,:,1:,:]-target_loss[:,:,:-1,:]) * multiplier_y
        edge = ((dx-tx).square().mean()+(dy-ty).square().mean())
        delta = correction().reshape(args.rows,args.columns) / max_delta_m
        trust = delta.square().mean()
        # Regularize actual geometry corrections, not control-grid sizes.
        # Differences represent slope / (max_delta/pitch), so coarse/fine/full
        # modes receive comparable penalty scales.
        slope = ((delta[:,1:]-delta[:,:-1]).square().mean() +
                 (delta[1:,:]-delta[:-1,:]).square().mean())
        curv = ((delta[:,2:]-2*delta[:,1:-1]+delta[:,:-2]).square().mean() +
                (delta[2:,:]-2*delta[1:-1,:]+delta[:-2,:]).square().mean())
        shape = slope + curv
        loss = (pixel + args.edge_weight*edge + args.trust_weight*trust +
                args.smoothness_weight*shape + args.loss_weight*capture_dist)
        stats = {"pixel":pixel,"edge":edge,"trust":trust,"shape":shape,
                 "capture":capture_dist,"fraction":fraction}
        return loss, stats

    return torch, params, corrected, objective, render, base_z, target


def independently_raytrace(args, surface: Path, plate: Path, output_dir: Path,
                           density: Path, rays: int, seed: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(args.raytracer),
        '--surface', str(surface), '--plate', str(plate), '--density', str(density),
        '--output', str(output_dir/'comparison.png'), '--raw-output-dir', str(output_dir),
        '--rays', str(rays), '--smooth-px', '0',
        '--distance', str(args.distance), '--pixels', str(args.validation_pixels),
        '--image-pixels', str(max(512, args.validation_pixels)),
        '--seed', str(seed), '--exposure-smoothing-px', '0',
        '--width-mm', str(args.width_m*1000), '--height-mm', str(args.height_m*1000),
        '--n-glass', str(args.n_glass)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    metrics = json.loads((output_dir/'metrics.json').read_text(encoding='utf-8'))
    if metrics.get('rays') != rays or metrics.get('seed') != seed or metrics.get('metric_smoothing_px') != 0:
        raise RuntimeError('Independent ray-trace provenance or zero smoothing check failed')
    return metrics


def score_metrics(metrics):
    """Require the independent tracer's real metrics; never substitute zeros.

    Missing values would create apparently plausible composite quality scores,
    so a mismatched ray-tracer version must fail loudly instead.
    """
    edge_key = 'edge_correlation_raw' if 'edge_correlation_raw' in metrics else 'edge_correlation'
    detail_key = 'highpass_correlation_raw' if 'highpass_correlation_raw' in metrics else 'highpass_correlation'
    multiscale = metrics.get('multiscale_correlation')
    if not isinstance(multiscale, dict) or '0.0' not in multiscale or '0.5' not in multiscale:
        raise ValueError('Independent ray tracer did not provide raw and 0.5px correlation metrics')
    def real(value, field):
        if value is None or not np.isfinite(float(value)):
            raise ValueError(f'Missing or invalid independent metric: {field}')
        return float(value)
    return {'edge': real(metrics.get(edge_key), edge_key),
            'highpass': real(metrics.get(detail_key), detail_key),
            'raw': real(multiscale['0.0'], 'multiscale_correlation.0.0'),
            'coarse': real(multiscale['0.5'], 'multiscale_correlation.0.5'),
            'capture': real(metrics.get('screen_ray_fraction'), 'screen_ray_fraction')}


def evaluate_convergence(args, surface, plate, candidate_surface, candidate_plate, density, folder):
    """Progressively resolve MC noise and replicate the highest-ray comparison.

    Paired runs at a given (rays, seed) use common random numbers, making
    candidate-vs-original differences much less noisy. Two *distinct* seeds
    at highest rays test that an improvement survives sampling variation.
    """
    levels = [int(n) for n in args.validation_levels.split(',')]
    if sorted(set(levels)) != levels or len(levels)<2:
        raise ValueError('validation-levels must be two or more ascending ray counts')
    seeds = [int(x) for x in args.validation_seeds.split(',')]
    if len(set(seeds)) < 2:
        raise ValueError('At least two different validation seeds required')
    comparisons=[]
    for rays in levels:
        used_seeds = seeds if rays == levels[-1] else seeds[:1]
        for seed in used_seeds:
            print(f'Independent comparison: {rays:,} rays, seed {seed} (each surface)', flush=True)
            folder_pair = folder / 'validation' / f'{rays}_seed{seed}'
            original = independently_raytrace(args,surface,plate,folder_pair/'original',density,rays,seed)
            candidate = independently_raytrace(args,candidate_surface,candidate_plate,folder_pair/'candidate',density,rays,seed)
            a=score_metrics(original); b=score_metrics(candidate)
            da = (a['edge']+a['highpass'])/2
            db = (b['edge']+b['highpass'])/2
            delta={key:round(b[key]-a[key],9) for key in a}
            delta['detail']=round(db-da,9)
            comparisons.append({'rays':rays,'seed':seed,'original':a,'candidate':b,'delta':delta})
            print(f'  detail {da:.6f}->{db:.6f} (delta {delta["detail"]:+.6f}); '
                  f'raw correlation delta {delta["raw"]:+.6f}; '
                  f'capture delta {delta["capture"]:+.6f}',flush=True)
    quality = quality_from_checks(comparisons)
    # Backward-compatible fields used by the existing UI; scoring is now
    # defined independently of the training loss and older 0.002 edge gate.
    hi = levels[-1]
    latest = [c for c in comparisons if c['rays'] == hi]
    mean_hi = float(np.mean([x['delta']['detail'] for x in latest]))
    min_hi = min(x['delta']['detail'] for x in latest)
    accepted = quality['classification'] == 'confirmed_improvement'
    reason = quality['reason']
    print(f'  Optical quality index: {quality["classification"]}; '
          f'delta {quality["comparison"]["mean_delta_points"]:+.4f} points '
          f'over {quality["high_ray_seed_count"]} independent high-ray seeds', flush=True)
    return {'accepted': bool(accepted), 'reason': reason,
            'comparison_levels': levels, 'high_ray_seeds': seeds,
            'mean_high_detail_improvement': mean_hi,
            'min_high_detail_improvement': float(min_hi),
            'checks': comparisons, 'quality': quality}




def candidate_is_publishable(geometry, folder):
    """Only complete, valid geometry controls availability, not optical scores."""
    required=('refined_surface.obj','refined_plate.obj','refined_plate.stl')
    if any(not (folder/n).is_file() or (folder/n).stat().st_size==0 for n in required):
        raise ValueError('Incomplete refined geometry; cannot publish the candidate')
    backing=float(geometry['minimum_backing_mm'])
    if not np.isfinite(backing) or backing < 3.0 - 1e-6:
        raise ValueError('Invalid minimum backing geometry')
    return True


def verification_unavailable(args, reason, status):
    return {'accepted':False,'status':status,'reason':reason,
            'comparison_levels':[int(x) for x in args.validation_levels.split(',')],
            'high_ray_seeds':[int(x) for x in args.validation_seeds.split(',')],
            'mean_high_detail_improvement':0.0,'min_high_detail_improvement':0.0,
            'checks':[],'quality':quality_from_checks([])}


def run_informational_ray_verification(args, reference_surface, reference_plate,
                                      candidate_surface, candidate_plate, density,
                                      folder, has_change):
    """Preserve paired ray-tracing evidence, never use it to veto exported geometry."""
    if not has_change:
        return verification_unavailable(args,'No measurable surface change; validation not informative.','not_run')
    try:
        result=evaluate_convergence(args,reference_surface,reference_plate,
                                    candidate_surface,candidate_plate,density,folder)
        result['status']='completed'
        return result
    except Exception as exc:
        reason=f'{type(exc).__name__}: {exc}'
        print(f'Independent ray verification unavailable: {reason}; geometry remains available',flush=True)
        return verification_unavailable(args,reason,'error')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surface',type=Path,required=True)
    p.add_argument('--plate',type=Path,required=True)
    p.add_argument('--start-surface',type=Path,default=None,help='Saved refinement to resume, keeping original-surface bounds')
    p.add_argument('--start-plate',type=Path,default=None,help='Matching full plate of the saved refinement')
    p.add_argument('--density',type=Path,required=True)
    p.add_argument('--raytracer',type=Path,default=Path(__file__).with_name('forward_raytrace_image.py'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--columns',type=int,required=True)
    p.add_argument('--rows',type=int,required=True)
    p.add_argument('--distance',type=float,default=1.5)
    p.add_argument('--width-m',type=float,default=0.0635)
    p.add_argument('--height-m',type=float,default=0.0889)
    p.add_argument('--n-glass',type=float,default=1.4585)
    p.add_argument('--iterations',type=int,default=160)
    p.add_argument('--renderer',choices=('flux','sampled'),default='flux',
                   help='1C exact differentiable triangle-flux renderer (default), or legacy sampled splat')
    p.add_argument('--flux-backend',choices=('numba','torch'),default='numba')
    p.add_argument('--flux-face-batch-size',type=int,default=1024)
    p.add_argument('--flux-pixel-batch-size',type=int,default=8192)
    p.add_argument('--flux-max-cells-per-face',type=int,default=16384)
    p.add_argument('--flux-background-weight',type=float,default=0.5)
    p.add_argument('--flux-feature-weight',type=float,default=2.0)
    p.add_argument('--face-samples',type=int,default=0,help='0=ALL faces (default); optional subset for experiments')
    p.add_argument('--face-batch-size',type=int,default=4096)
    p.add_argument('--samples-per-face',type=int,choices=(4,9,16),default=9)
    p.add_argument('--checkpoint',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--detector-pixels',type=int,choices=(128,256,512),default=256)
    p.add_argument('--validation-pixels',type=int,choices=(128,256,512),default=256,
                   help='Independent Monte Carlo metric grid; does not modify training geometry')
    p.add_argument('--correction-mode',choices=('coarse','fine','full'),default='fine')
    p.add_argument('--control-columns',type=int,default=None)
    p.add_argument('--control-rows',type=int,default=None)
    p.add_argument('--max-delta-um',type=float,default=10.0)
    p.add_argument('--edge-weight',type=float,default=1.0)
    p.add_argument('--trust-weight',type=float,default=0.025)
    p.add_argument('--smoothness-weight',type=float,default=0.05)
    p.add_argument('--loss-weight',type=float,default=0.25)
    p.add_argument('--training-sigma',type=float,default=0.0)
    p.add_argument('--learning-rate',type=float,default=0.01,
                   help='Initial dimensionless Adam step; backtracking reduces it automatically')
    p.add_argument('--minimum-learning-rate',type=float,default=1e-7)
    p.add_argument('--max-backtracks',type=int,default=12)
    p.add_argument('--early-stop-patience',type=int,default=16)
    p.add_argument('--min-height-step-um',type=float,default=0.001,
                   help='Stop after patience steps with negligible physical height movement')
    p.add_argument('--relative-loss-tolerance',type=float,default=1e-7)
    p.add_argument('--gradient-norm-tolerance',type=float,default=1e-9)
    p.add_argument('--gradient-check-probes',type=int,default=2,
                   help='Finite-difference spot checks at the initial surface; 0 disables')
    p.add_argument('--precision',choices=('float32','float64'),default='float64')
    p.add_argument('--validation-levels',type=str,default='1000000,5000000,10000000')
    p.add_argument('--validation-seeds',type=str,default='7,19,31,43,59')
    p.add_argument('--min-detail-improvement',type=float,default=0.002)
    p.add_argument('--publish-rays',type=int,default=10000000)
    p.add_argument('--seed',type=int,default=7)
    args=p.parse_args()
    if (args.start_surface is None) != (args.start_plate is None):
        p.error('Supply both --start-surface and --start-plate, or neither')
    if args.start_surface is not None and args.correction_mode != 'full':
        p.error('Continuing from a saved candidate requires --correction-mode full')
    if args.renderer=='flux' and args.training_sigma!=0:
        p.error('--renderer flux requires --training-sigma 0: no artificial training blur')
    if args.renderer=='flux' and args.flux_backend=='numba' and args.precision!='float64':
        p.error('--flux-backend numba requires --precision float64')
    levels=[int(x) for x in args.validation_levels.split(',')]
    seeds=[int(x) for x in args.validation_seeds.split(',')]
    if not (16<=args.columns<=1024 and 16<=args.rows<=1024 and
            1<=args.iterations<=10000 and 0<=args.face_samples<=1000000 and
            128<=args.face_batch_size<=16384 and
            32<=args.flux_face_batch_size<=16384 and
            128<=args.flux_pixel_batch_size<=65536 and
            4<=args.flux_max_cells_per_face<=262144 and
            0<=args.flux_background_weight<=20 and
            0<=args.flux_feature_weight<=20 and
            0<args.max_delta_um<=30 and 0<=args.training_sigma<=2 and
            0<=args.edge_weight<=10 and 0<args.minimum_learning_rate<=args.learning_rate<=0.5 and
            1<=args.max_backtracks<=20 and 1<=args.early_stop_patience<=100 and
            0<=args.min_height_step_um<=1 and 0<=args.relative_loss_tolerance<1 and
            0<=args.gradient_norm_tolerance<=10 and
            0<=args.gradient_check_probes<=8 and
            0.20<=args.distance<=10 and args.width_m>0 and args.height_m>0 and
            args.n_glass>1 and 0<=args.publish_rays<=1000000000 and
            len(levels)>=2 and levels==sorted(set(levels)) and all(1000<=x<=1000000000 for x in levels)
            and len(set(seeds))>=2 and args.min_detail_improvement>=0):
        p.error('Invalid refinement configuration')
    args.surface=args.surface.resolve();args.plate=args.plate.resolve()
    args.density=args.density.resolve();args.raytracer=args.raytracer.resolve()
    folder=args.output_dir.resolve();folder.mkdir(parents=True,exist_ok=True)
    from hashlib import sha256
    def digest(path):
        h=sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        return h.hexdigest()
    hashes={x:digest(pth) for x,pth in [('original_surface',args.surface),('original_plate',args.plate),('density',args.density)]}
    start_hashes = ({'surface':digest(args.start_surface.resolve()),
                     'plate':digest(args.start_plate.resolve())} if args.start_surface else None)
    started=time.perf_counter()
    v,f=read_mesh(args.surface)
    if len(v)>400000:
        raise ValueError('Experimental refinement limit is 400,000 vertices; original optimizer unaffected')
    samples=min(len(f), args.face_samples) if args.face_samples else len(f)
    if args.renderer=='sampled' and samples*args.samples_per_face > 3_000_000:
        raise ValueError('Training would exceed 3 million differentiable ray samples. Choose 4 samples/face or a smaller face subset; original mesh is unchanged.')
    density=read_density(args.density)
    plate_v,_=read_mesh(args.plate)
    if len(plate_v)<len(v):
        raise ValueError('Plate has fewer vertices than optical surface')
    if not np.allclose(plate_v[:len(v), :2], v[:, :2], atol=1e-9, rtol=0):
        raise ValueError('Plate/surface XY mismatch: physical geometry cannot be trusted')
    aperture = np.array([args.width_m, args.height_m])
    if np.any(v[:, :2] < -1e-7) or np.any(v[:, :2] > aperture + 1e-7):
        raise ValueError('Source mesh exceeds configured physical aperture: check width/height metadata')
    top_z=plate_v[:len(v),2].copy()
    if args.renderer=='flux':
        from optics.flux_refiner import build_flux_refiner
        print('Training with exact differentiable triangle/pixel flux integration',flush=True)
        builder=build_flux_refiner
    else:
        print('Legacy sampled-splat renderer explicitly selected',flush=True)
        builder=build_refiner
    torch, parameters, corrected, objective, render, base_z, target=builder(args,v,f,density,top_z)
    initial_surface_error_m = None
    if args.start_surface is not None:
        parent_v, parent_faces = read_mesh(args.start_surface)
        parent_plate_v, parent_plate_faces = read_mesh(args.start_plate)
        original_plate_v, original_plate_faces = read_mesh(args.plate)
        if (not np.array_equal(parent_plate_faces, original_plate_faces) or
            parent_plate_v.shape != original_plate_v.shape or
            not np.allclose(parent_plate_v[:, :2], original_plate_v[:, :2], atol=1e-10, rtol=0)):
            raise ValueError('Starting candidate full plate has incompatible topology or XY coordinates')
        expected_top = top_z + (parent_v[:, 2] - v[:, 2])
        if not np.allclose(parent_plate_v[:len(v), 2], expected_top, atol=5e-10, rtol=0):
            raise ValueError('Starting candidate plate does not match its saved optical surface')
        initial_surface_error_m = initialize_from_saved_surface(
            torch,parameters,corrected,v,top_z,parent_v,f,parent_faces,
            args.columns,args.rows,args.max_delta_um)
        print(f'Continuing from selected saved surface (geometry restored to '
              f'{initial_surface_error_m*1e6:.6g} µm, original correction bounds preserved)',flush=True)
    def objective_at_parameters():
        try:
            return objective(corrected())
        except ValueError as exc:
            # Invalid facet geometry during a rejected line-search trial is
            # not a reason to terminate refinement: shrink the trial step.
            # Baseline validity is still enforced by initial finite loss.
            if args.renderer=='flux' and not torch.is_grad_enabled() and (
                'facet' in str(exc).lower() or 'projected' in str(exc).lower()):
                return (torch.tensor(float('inf'),dtype=parameters.dtype),{})
            raise

    # The first baseline is exactly the unmodified Ceres surface. The
    # differentiable loss uses the same zero-parameter reference geometry.
    with torch.no_grad():
        initial_loss = float(objective_at_parameters()[0])
    print(f'Initial surrogate loss {initial_loss:.9g}; adaptive starting step '
          f'{args.learning_rate:.6g}; precision {args.precision}', flush=True)
    gradient_checks=check_gradients(torch,parameters,objective_at_parameters,
                                    probes=args.gradient_check_probes)
    if gradient_checks['warning']:
        print('Gradient-check warning: ' + gradient_checks['warning'],flush=True)
    elif gradient_checks['probes']:
        print(f'Gradient checks passed ({len(gradient_checks["probes"])} probes; '
              f'max error {gradient_checks["max_relative_error"]:.3g})',flush=True)

    def log_step(step, budget, record):
        if step==1 or step%5==0 or step==budget:
            print(f'Refinement step {step}/{budget}: '
                  f'loss={record["post_update_loss"]:.9g}, '
                  f'best={record["best_loss"]:.9g}, '
                  f'accepted={record["accepted"]}, '
                  f'step={record["accepted_step_size"]:.3g}, '
                  f'height_step_um={record["max_height_step_um"]:.6g}, '
                  f'gradient_norm={record["gradient_norm"]:.4g}',flush=True)

    optimization=minimize_adaptive(
        torch,parameters,objective_at_parameters,
        max_iterations=args.iterations,
        initial_step=args.learning_rate,
        min_step=args.minimum_learning_rate,
        backtracks=args.max_backtracks,
        patience=args.early_stop_patience,
        relative_tolerance=args.relative_loss_tolerance,
        min_height_step_um=args.min_height_step_um,
        gradient_tolerance=args.gradient_norm_tolerance,
        heights_fn=corrected,progress=log_step)
    initial=optimization['initial_loss']
    best=optimization['best_loss']
    history=optimization['history']
    print(f'Adaptive refinement stopped: {optimization["stopping_reason"]}; '
          f'{optimization["accepted_steps"]} accepted updates, '
          f'{optimization["declined_steps"]} declined; '
          f'loss {initial:.9g} -> {best:.9g}',flush=True)
    (folder/'training_history.json').write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
    with torch.no_grad():
        final_plate_z=corrected().cpu().numpy().astype(np.float64)
        # Exact export surface is always the original surface + plate Z change.
        new_surface_z=v[:,2] + (final_plate_z-top_z)
    geometry=export_candidate(args.surface,args.plate,new_surface_z,folder,args.columns,args.rows)
    history_tail=[x['best_loss'] for x in history[-min(10,len(history)):]]
    convergence={'initial_loss':initial,'best_loss':best,
                 'relative_improvement':optimization['relative_improvement'],
                 'last_ten_best_range':max(history_tail)-min(history_tail) if history_tail else 0.0,
                 'gradient_norm_last':history[-1]['gradient_norm'] if history else None,
                 'correction_mode':args.correction_mode,
                 'correction_parameters':int(parameters.numel()),
                 'max_absolute_correction_um':float(np.max(np.abs(new_surface_z-v[:,2]))*1e6),
                 'max_change_from_start_um':float(np.max(np.abs(new_surface_z-(parent_v[:,2] if args.start_surface else v[:,2])))*1e6),
                 'attempted_iterations':optimization['attempted_iterations'],
                 'accepted_steps':optimization['accepted_steps'],
                 'declined_steps':optimization['declined_steps'],
                 'stopping_reason':optimization['stopping_reason'],
                 'final_learning_rate':optimization['final_step_size'],
                 'min_accepted_height_step_um':optimization['min_accepted_height_step_um'],
                 'gradient_check':gradient_checks}
    # A successfully exported geometrically valid candidate is always retained.
    # Monte Carlo quality classifications are secondary verification, not gates.
    accept=candidate_is_publishable(geometry,folder)
    nontrivial_change=convergence['max_absolute_correction_um'] >= 0.0001
    training_progress=best < initial - max(1e-13,abs(initial)*1e-11)
    if nontrivial_change:
        print('Independent ray-tracing verification (informational only)',flush=True)
    validation=run_informational_ray_verification(
        args,args.surface,args.plate,folder/'refined_surface.obj',
        folder/'refined_plate.obj',args.density,folder,nontrivial_change)
    continuation_validation=None
    if args.start_surface is not None:
        continuation_validation=run_informational_ray_verification(
            args,args.start_surface,args.start_plate,folder/'refined_surface.obj',
            folder/'refined_plate.obj',args.density,folder/'continuation_comparison',nontrivial_change)
    if args.publish_rays > 0:
        try:
            independently_raytrace(args,folder/'refined_surface.obj',
                folder/'refined_plate.obj',folder/'final_render',args.density,args.publish_rays,args.seed)
        except Exception as exc:
            print(f'Optional ray image unavailable: {type(exc).__name__}: {exc}',flush=True)
    print('Valid refined surface saved and available regardless of ray-tracing verification.',flush=True)
    checks=validation['checks']
    default_check=(next((x for x in reversed(checks) if x['seed']==seeds[0]), checks[-1])
                   if checks else None)
    before=(default_check['original'] if default_check else dict(edge=0.0, highpass=0.0, coarse=0.0, capture=0.0))
    after=(default_check['candidate'] if default_check else dict(edge=0.0, highpass=0.0, coarse=0.0, capture=0.0))
    quality = validation.get('quality') or quality_from_checks([])
    quality_delta = (quality.get('comparison') or {}).get('mean_delta_points')
    alignment = {
        'training_loss_improved': bool(training_progress),
        'independent_index_delta_points': quality_delta,
        'directions_agree': (bool(training_progress) == (quality_delta > 0))
                            if quality_delta is not None else None,
         'training_objective': ('exact triangle overlap + pixel/feature/background/edge loss '
                               '+ geometric/capture regularizers' if args.renderer=='flux'
                               else 'sampled bilinear splat + pixel/edge/geometry loss'),
        'independent_objective': '45% edge correlation + 30% raw correlation + '
                                 '15% high-pass correlation + 10% light capture',
        'note': ('Training uses differentiable triangle/pixel overlap; validation uses '
                 'independent unsmoothed Monte Carlo. Perceptual scores are not '
                 'automatically equivalent to true legibility.' if args.renderer=='flux'
                 else 'Legacy sampled renderer versus independent Monte Carlo.')
    }
    report={'accepted':bool(accept),'status':'accepted',
            'acceptance_basis':'valid_complete_geometry',
            'ray_tracing_verification':{'original_status':validation['status'],
              'original_classification':(validation.get('quality') or {}).get('classification'),
              'parent_status':continuation_validation.get('status') if continuation_validation else None,
              'parent_classification':(continuation_validation.get('quality') or {}).get('classification') if continuation_validation else None},
            'note':'Valid refined geometry saved; independent ray-tracing verification is informational.',
            'initial_surrogate_loss':initial,'best_surrogate_loss':best,
            'original':{'edge_correlation':before['edge'],'highpass_correlation':before['highpass'],
                        'corr_0_5':before['coarse'],'screen_ray_fraction':before['capture']},
            'candidate':{'edge_correlation':after['edge'],'highpass_correlation':after['highpass'],
                         'corr_0_5':after['coarse'],'screen_ray_fraction':after['capture']},
            'validation':validation,'continuation_validation':continuation_validation,
            'starting_source_hashes':start_hashes,
            'initial_continuation_geometry_error_um':(initial_surface_error_m*1e6 if initial_surface_error_m is not None else None),
            'quality':quality,
            'training_evaluation_alignment':alignment,
            'convergence':convergence,
            'settings':{'renderer':args.renderer,'flux_backend':args.flux_backend,'flux_feature_weight':args.flux_feature_weight,
                        'flux_background_weight':args.flux_background_weight,
                        'flux_face_batch_size':args.flux_face_batch_size,
                        'flux_pixel_batch_size':args.flux_pixel_batch_size,
                        'iterations':args.iterations,'max_delta_um':args.max_delta_um,
                        'face_samples':samples,'samples_per_face':args.samples_per_face,
                        'detector_pixels':args.detector_pixels,
                        'validation_pixels':args.validation_pixels,
                        'training_sigma':args.training_sigma,
                        'edge_weight':args.edge_weight,'correction_mode':args.correction_mode,
                        'validation_levels':levels, 'validation_seeds':seeds,
                        'distance_m':args.distance,
                        'learning_rate':args.learning_rate,
                        'minimum_learning_rate':args.minimum_learning_rate,
                        'max_backtracks':args.max_backtracks,
                        'early_stop_patience':args.early_stop_patience,
                        'min_height_step_um':args.min_height_step_um,
                        'relative_loss_tolerance':args.relative_loss_tolerance,
                        'gradient_check_probes':args.gradient_check_probes,
                        'precision':args.precision},
            'geometry':geometry,'source_hashes':hashes,
            'seconds':round(time.perf_counter()-started,2)}
    (folder/'refinement.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'Refinement saved; ray-trace verification {validation["status"]} '
          f'/ {(validation.get("quality") or {}).get("classification", "not_evaluated")}; '
          f'detail delta {validation["mean_high_detail_improvement"]:+.6f}',flush=True)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
