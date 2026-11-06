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
    new_total = backing_m + new_sag
    plate_vertices[:count, 2] = backing_m + (z_new - z_new.min())
    # The original plate includes an optional outer collar. Its top perimeter
    # vertices are located immediately after the 2*N optical vertices.
    perimeter = 2*(columns + rows)-4
    extra = len(plate_vertices) - 2*count
    if extra not in (0, 2*perimeter):
        raise ValueError("Unexpected plate collar layout: cannot safely export refined solid")
    if extra:
        plate_vertices[2*count:2*count+perimeter, 2] = new_total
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


def build_refiner(args, original_v, faces, density, plate_top_z):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    dt = torch.float32
    grid_shape = (args.rows, args.columns)
    if len(original_v) != args.rows*args.columns:
        raise ValueError("Surface vertex count is not rows * columns")
    # Choose fixed, deterministic quadrature points on selected optical faces.
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(faces), size=min(args.face_samples, len(faces)), replace=False)
    sample_faces = faces[chosen]
    face_i = torch.as_tensor(sample_faces, dtype=torch.int64, device=device)
    xy = torch.as_tensor(original_v[:, :2], dtype=dt, device=device)
    # The independent tracer refracts from the raised plate top, not from
    # the relative surface-only OBJ Z coordinates.
    base_z = torch.as_tensor(plate_top_z, dtype=dt, device=device)
    target_np = np.asarray(Image.fromarray(density.astype('float32')).resize(
        (args.detector_pixels, args.detector_pixels), Image.Resampling.BILINEAR), np.float32)
    target = torch.tensor(target_np, dtype=dt)
    target = target / target.sum()
    target = target * target.numel()
    target = target.reshape(1,1,args.detector_pixels,args.detector_pixels)
    # Rays inside each triangle are deterministic and identically weighted.
    barycentric = torch.as_tensor([
        [1/3,1/3,1/3], [0.6,0.2,0.2], [0.2,0.6,0.2], [0.2,0.2,0.6],
    ], dtype=dt, device=device)
    yy = torch.linspace(0, 1, args.rows, dtype=dt)
    xx = torch.linspace(0, 1, args.columns, dtype=dt)
    # Anchor the boundary to preserve continuity with the original plate collar.
    taper = (torch.sin(np.pi*yy).square()[:,None] * torch.sin(np.pi*xx).square()[None,:]).reshape(-1)
    control_h = max(4, min(args.control_rows, args.rows))
    control_w = max(4, min(args.control_columns, args.columns))
    parameters = torch.nn.Parameter(torch.zeros((1,1,control_h,control_w), dtype=dt))

    def corrected():
        delta = F.interpolate(parameters, size=grid_shape, mode="bilinear", align_corners=True).flatten()
        return base_z + args.max_delta_um*1e-6 * torch.tanh(delta) * taper

    def render(z):
        ids = face_i
        xyz = torch.cat((xy, z[:, None]), dim=1)[ids]  # F,3,3
        cross = torch.linalg.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
        n = F.normalize(cross, dim=1, eps=1e-9)
        ci = n[:,2]
        # n_incident/n_transmitted = n_glass. Matches the existing ray tracer.
        tangent = -ci[:,None] * n
        tangent = tangent + torch.tensor([0.,0.,1.], dtype=dt)
        k = 1 - args.n_glass**2 * (tangent*tangent).sum(dim=1)
        outgoing = args.n_glass*tangent + torch.sqrt(torch.clamp(k, min=1e-7))[:,None]*n
        hit = torch.einsum('bj,fjk->fbk', barycentric, xyz)
        projected = hit + ((args.distance - hit[:,:,2]) / torch.clamp(outgoing[:,None,2], min=1e-4))[:,:,None] * outgoing[:,None,:]
        points = projected[:,:,0:2].reshape(-1,2)
        valid = (k > 1e-5) & (ci > 0.01) & (outgoing[:,2] > 1e-4)
        # All selected triangles are approximately equal area (regular XY grid).
        # Discard rays outside the detector but do not renormalize to a fixed
        # on-screen power: that avoids hiding lost rays in the objective.
        px = points[:,0] / args.width_m * args.detector_pixels - 0.5
        py = points[:,1] / args.height_m * args.detector_pixels - 0.5
        inside = (px>=0) & (px < args.detector_pixels-1) & (py>=0) & (py<args.detector_pixels-1)
        inside = inside & valid[:,None].expand(-1,len(barycentric)).reshape(-1)
        xi = torch.floor(px).to(torch.long).clamp(0,args.detector_pixels-2)
        yi = torch.floor(py).to(torch.long).clamp(0,args.detector_pixels-2)
        fx = (px-xi).clamp(0,1)
        fy = (py-yi).clamp(0,1)
        w00=(1-fx)*(1-fy)*inside; w01=fx*(1-fy)*inside
        w10=(1-fx)*fy*inside; w11=fx*fy*inside
        histogram = torch.zeros(args.detector_pixels**2, dtype=dt)
        bins=args.detector_pixels
        histogram = histogram.index_add(0, yi*bins+xi, w00)
        histogram = histogram.index_add(0, yi*bins+xi+1, w01)
        histogram = histogram.index_add(0, (yi+1)*bins+xi, w10)
        histogram = histogram.index_add(0, (yi+1)*bins+xi+1, w11)
        hist = histogram.reshape(1,1,bins,bins)
        hist = hist / (len(points) + 1e-9) * target.numel()
        return hist, inside.float().mean()

    # Fixed, transparent differentiable Gaussian filter for the *training
    # objective only*. The baseline photo and validation rays are unsmoothed.
    # It stabilizes gradient estimates from finite quadrature samples.
    sigma = args.training_sigma
    if sigma > 0:
        radius = max(1,int(np.ceil(3*sigma)))
        coord = torch.arange(-radius,radius+1,dtype=dt)
        gauss = torch.exp(-0.5*(coord/sigma)**2)
        gauss = gauss / gauss.sum()
        kernel = (gauss[:,None]*gauss[None,:]).reshape(1,1,2*radius+1,2*radius+1)
        def filt(a):
            return F.conv2d(F.pad(a, (radius,)*4, mode='reflect'), kernel)
    else:
        def filt(a):return a
    target_blurred = filt(target)

    def objective(z):
        render_img, fraction = render(z)
        pred = filt(render_img)
        # target/ray histograms scaled to average irradiance ~1.
        pix_loss = torch.mean((pred - target_blurred).square())
        # Image gradients directly reward detail and boundary accuracy.
        edge_x = torch.mean((pred[:,:,:,1:]-pred[:,:,:,:-1] -
                             (target_blurred[:,:,:,1:]-target_blurred[:,:,:,:-1])).square())
        edge_y = torch.mean((pred[:,:,1:,:]-pred[:,:,:-1,:] -
                             (target_blurred[:,:,1:,:]-target_blurred[:,:,:-1,:])).square())
        # Prefer small, slowly varying corrections over fresh high-frequency
        # oscillations. Both penalties are zero for the original surface.
        controls = torch.tanh(parameters)
        trust = controls.square().mean()
        bend = (controls[:,:,:,1:]-controls[:,:,:,:-1]).square().mean() + \
               (controls[:,:,1:,:]-controls[:,:,:-1,:]).square().mean()
        loss = (pix_loss + args.edge_weight*(edge_x+edge_y) +
                args.trust_weight*trust + args.smoothness_weight*bend +
                args.loss_weight*(1-fraction).square())
        return loss, (float(pix_loss.detach()),float(edge_x.detach()+edge_y.detach()),float(fraction.detach()))

    return torch, parameters, corrected, objective, render, base_z, target


def independently_raytrace(args, surface: Path, plate: Path, output_dir: Path, density: Path):
    subprocess.run([sys.executable, str(args.raytracer),
        '--surface', str(surface), '--plate', str(plate), '--density', str(density),
        '--output', str(output_dir / 'comparison.png'), '--raw-output-dir', str(output_dir),
        '--rays', str(args.validation_rays), '--smooth-px', '0',
        '--distance', str(args.distance), '--pixels', '256', '--image-pixels','512',
        '--seed', str(args.seed), '--exposure-smoothing-px','1.5',
        '--width-mm', str(args.width_m * 1000), '--height-mm', str(args.height_m * 1000),
        '--n-glass', str(args.n_glass),
    ], check=True, stdout=subprocess.DEVNULL)
    return json.loads((output_dir / 'metrics.json').read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surface',type=Path,required=True)
    p.add_argument('--plate',type=Path,required=True)
    p.add_argument('--density',type=Path,required=True)
    p.add_argument('--raytracer',type=Path,default=Path(__file__).with_name('forward_raytrace_image.py'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--columns',type=int,required=True)
    p.add_argument('--rows',type=int,required=True)
    p.add_argument('--distance',type=float,default=1.5)
    p.add_argument('--width-m',type=float,default=0.0635)
    p.add_argument('--height-m',type=float,default=0.0889)
    p.add_argument('--n-glass',type=float,default=1.4585)
    p.add_argument('--iterations',type=int,default=40)
    p.add_argument('--face-samples',type=int,default=24000)
    p.add_argument('--detector-pixels',type=int,default=128)
    p.add_argument('--control-columns',type=int,default=32)
    p.add_argument('--control-rows',type=int,default=44)
    p.add_argument('--max-delta-um',type=float,default=3.0)
    p.add_argument('--edge-weight',type=float,default=0.4)
    p.add_argument('--trust-weight',type=float,default=0.025)
    p.add_argument('--smoothness-weight',type=float,default=0.05)
    p.add_argument('--loss-weight',type=float,default=0.25)
    p.add_argument('--training-sigma',type=float,default=1.2)
    p.add_argument('--learning-rate',type=float,default=0.05)
    p.add_argument('--validation-rays',type=int,default=1000000)
    p.add_argument('--publish-rays',type=int,default=10000000)
    p.add_argument('--seed',type=int,default=7)
    args=p.parse_args()
    if not (16<=args.columns<=1024 and 16<=args.rows<=1024 and 1<=args.iterations<=200 and
            4000<=args.face_samples<=150000 and 64<=args.detector_pixels<=512 and
            0<args.max_delta_um<=30 and 100000<=args.validation_rays<=10000000 and
            0.25<=args.distance<=10 and 10000<=args.publish_rays<=1000000000 and 0<args.training_sigma<=3 and
            0<args.learning_rate<=0.5 and args.n_glass>1 and args.width_m>0 and args.height_m>0):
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
    start=time.perf_counter()
    v,f=read_mesh(args.surface)
    if len(v)>400000:
        raise ValueError("Experimental refinement currently supports up to 400,000 surface vertices; baseline optimizer is unchanged")
    density=read_density(args.density)
    original_plate_v, _ = read_mesh(args.plate)
    if len(original_plate_v) < len(v):
        raise ValueError("Plate has fewer vertices than optical surface")
    top_z = original_plate_v[:len(v),2].copy()
    torch,parameters,corrected,objective,render,base_z,target = build_refiner(args,v,f,density,top_z)
    opt=torch.optim.Adam([parameters],lr=args.learning_rate)
    with torch.no_grad():
        initial_loss,initial_stats=objective(base_z)
    best=float(initial_loss)
    best_control=None
    for step in range(args.iterations):
        opt.zero_grad()
        z=corrected()
        loss,stats=objective(z)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite refinement loss; original geometry is unchanged')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameters],max_norm=10.0)
        opt.step()
        if (step+1)%5==0 or step==0 or step==args.iterations-1:
            with torch.no_grad():
                updated_loss,_=objective(corrected())
                val=float(updated_loss)
                if val<best:
                    best=val
                    best_control=parameters.detach().clone()
            print(f'Refinement step {step+1}/{args.iterations}: loss={float(loss.detach()):.6g} best={best:.6g}, rays_on_screen={stats[2]:.2%}',flush=True)
    if best_control is None:
        best_control=torch.zeros_like(parameters)
    with torch.no_grad():
        parameters.copy_(best_control)
        corrected_plate_z=corrected().cpu().numpy().astype(np.float64)
        z=v[:,2] + (corrected_plate_z-top_z)
    # Export candidate separately, so the source mesh can never be overwritten.
    geometry=export_candidate(args.surface,args.plate,z,folder,args.columns,args.rows)
    print('Independent validation: identical ray count and seed for original/refined surface',flush=True)
    original_metrics=independently_raytrace(args,args.surface,args.plate,folder/'validation_original',args.density)
    candidate_metrics=independently_raytrace(args,folder/'refined_surface.obj',folder/'refined_plate.obj',folder/'validation_candidate',args.density)
    def val(metrics,key):
        v=metrics.get(key)
        return float(v) if v is not None and np.isfinite(v) else 0.0
    corr_before=float(original_metrics.get('multiscale_correlation',{}).get('0.5') or 0)
    corr_after=float(candidate_metrics.get('multiscale_correlation',{}).get('0.5') or 0)
    edge_before=val(original_metrics,'edge_correlation');edge_after=val(candidate_metrics,'edge_correlation')
    high_before=val(original_metrics,'highpass_correlation');high_after=val(candidate_metrics,'highpass_correlation')
    screen_before=val(original_metrics,'screen_ray_fraction');screen_after=val(candidate_metrics,'screen_ray_fraction')
    # Fail closed: require meaningful detail improvement without sacrificing
    # coarse correlation, screen capture or creating a dangerous relief.
    accept=(best< float(initial_loss)*0.999 and
        (edge_after-edge_before>0.002 or high_after-high_before>0.002) and
        corr_after>=corr_before-0.003 and screen_after>=screen_before-0.015)
    if accept:
        print(f'Accepted candidate: publishing {args.publish_rays:,} unsmoothed rays for Inspect',flush=True)
        original_validation_count=args.validation_rays
        args.validation_rays=args.publish_rays
        publish_metrics=independently_raytrace(args,folder/'refined_surface.obj',
            folder/'refined_plate.obj',folder/'final_render',args.density)
        args.validation_rays=original_validation_count
        if publish_metrics.get('metric_smoothing_px') != 0 or publish_metrics.get('rays') != args.publish_rays:
            raise RuntimeError('Published refinement projection must be raw, unsmoothed and provenance-checked')
    report={
        'accepted': bool(accept),
        'status': 'accepted' if accept else 'rejected',
        'note': ('Candidate accepted only if held-out independent ray tracing improves fine-detail '
                 'correlation without material coarse-quality or capture loss. Initial surface is unchanged.'),
        'initial_surrogate_loss': float(initial_loss),
        'best_surrogate_loss': best,
        'original': {'edge_correlation':edge_before,'highpass_correlation':high_before,'corr_0_5':corr_before,'screen_ray_fraction':screen_before},
        'candidate':{'edge_correlation':edge_after,'highpass_correlation':high_after,'corr_0_5':corr_after,'screen_ray_fraction':screen_after},
        'settings':{'iterations':args.iterations,'max_delta_um':args.max_delta_um,'face_samples':args.face_samples,
           'detector_pixels':args.detector_pixels,'training_sigma':args.training_sigma,
           'validation_rays':args.validation_rays,'seed':args.seed,'distance_m':args.distance},
        'geometry':geometry,
        'source_hashes':hashes,
        'seconds':round(time.perf_counter()-start,2),
    }
    (folder/'refinement.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f"Refinement {report['status']}: edge={edge_before:.4f}->{edge_after:.4f}, highpass={high_before:.4f}->{high_after:.4f}",flush=True)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
