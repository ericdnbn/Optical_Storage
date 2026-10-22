
"""Test 38: rectangular transfer functions, Fresnel integral, plate propagation,
Fresnel boundaries, cached/full equivalence, and gradients. Run in project root.
No training and no fine-resolution convergence claim.
"""
import math
import torch
from optics.volume import RectangularPrism, Sphere
from optics.solvers.split_step import (SplitStepSolver, make_transfer_function_batch,
    propagate_to_detector_fresnel)

class FixedGaussian:
    def __init__(self, device, dtype=torch.float64):
        self.device, self.dtype = device, dtype
    def sample(self, num_samples=1, resample=False):
        assert num_samples == 1
        z = torch.zeros(1, device=self.device, dtype=self.dtype)
        return z + 532e-9, z, z, z + 1
    def generate_fields(self, volume, wavelengths, theta_x, theta_y):
        ny, nx = volume.grid_shape[-2:]
        y = (torch.arange(ny, device=self.device, dtype=self.dtype) - (ny-1)/2) * volume.voxel_size
        x = (torch.arange(nx, device=self.device, dtype=self.dtype) - (nx-1)/2) * volume.voxel_size
        Y, X = torch.meshgrid(y, x, indexing='ij')
        return torch.exp(-(X.square() + Y.square()) / (0.35e-3**2)).to(torch.complex128)[None]

def compare(name, a, b, tol=1e-8):
    err = (torch.linalg.vector_norm(a-b) / torch.linalg.vector_norm(b).clamp_min(1e-30)).item()
    print(f'{name}: {err:.3e}')
    assert math.isfinite(err) and err < tol, (name, err)

def main():
    torch.set_default_dtype(torch.float64)
    device = torch.device('cpu')
    dx = 50e-6  # deliberately coarse, fast functional regression
    plate = RectangularPrism(size_z=0.20e-3, size_y=0.60e-3, size_x=0.90e-3,
                             voxel_size=dx, padding_fraction=0.20, device=device)
    assert plate.grid_shape[-2] != plate.grid_shape[-1], plate.grid_shape
    print('Plate grid:', plate.grid_shape, 'object:', plate.object_shape)
    wl = torch.tensor([532e-9], device=device)
    H = make_transfer_function_batch(wavelengths=wl, voxel_size=dx,
                                      Ny=plate.grid_shape[-2], Nx=plate.grid_shape[-1], z=dx)
    assert H.shape == (1, *plate.grid_shape[-2:])
    assert torch.isfinite(H).all()
    illumination = FixedGaussian(device)
    field = illumination.generate_fields(plate, wl, None, None)
    out, meta = propagate_to_detector_fresnel(field, wl, dx, 1.5, 24, 0.01)
    assert out.shape == (1, 24, 24) and torch.isfinite(out).all()
    assert meta['exit_width_m'] != meta['exit_height_m']
    solver = SplitStepSolver(use_checkpoint=True, use_fresnel=True,
                             geometry_mode='voxel', normal_mode='flat',
                             propagation_scheme='strang', axial_substeps=2)
    kwargs = dict(voxel_size=dx, illumination=illumination, volume=plate,
                  distance_after_volume=1.5, num_samples=1, batch_size=1,
                  resample=False, detector_pixels=24, detector_width_m=0.01,
                  reference_scattered=False)
    nz, ny, nx = plate.object_shape
    z_start = 1
    depth = nz - z_start
    cache = solver.cache_entrance(plate, dx, illumination, z_start, 1, False)
    zeros = torch.zeros((depth, ny, nx), device=device)
    with torch.no_grad():
        full0 = solver.forward(torch.zeros(plate.object_shape), **kwargs)['combined']
        cached0 = solver.forward_from_cache(cache, zeros, plate, dx, 1.5, 24, 0.01)['combined']
    compare('plate zero-index cached/full', cached0, full0)
    yy, xx = torch.meshgrid(torch.linspace(-1,1,ny), torch.linspace(-1,1,nx), indexing='ij')
    compact = (0.0005 * (1 + xx * yy))[None].expand(depth,-1,-1).contiguous()
    full = torch.zeros(plate.object_shape)
    full[z_start:] = compact
    with torch.no_grad():
        a = solver.forward(full, **kwargs)['combined']
        b = solver.forward_from_cache(cache, compact, plate, dx, 1.5, 24, 0.01)['combined']
    compare('plate modified cached/full', b, a)
    x = compact.clone().detach().requires_grad_(True)
    y = full.clone().detach().requires_grad_(True)
    lc = solver.forward_from_cache(cache, x, plate, dx, 1.5, 24, 0.01)['combined'].square().mean()
    lf = solver.forward(y, **kwargs)['combined'].square().mean()
    gc, = torch.autograd.grad(lc, x)
    gf, = torch.autograd.grad(lf, y)
    assert torch.isfinite(gc).all() and gc.norm() > 0
    compare('plate cached/full gradient', gc, gf[z_start:], 1e-7)
    # Square-grid regression: rectangular Fresnel agrees with direct original square formula.
    N, M = 12, 18
    f = torch.randn((1,N,N), dtype=torch.complex128)
    z = 1.5; width = 0.01
    x0 = (torch.arange(N)-(N-1)/2)*dx
    X0 = (torch.arange(M)-(M-1)/2)*(width/M)
    k = 2*torch.pi/wl
    kernel = torch.exp((-1j*k/z)[:,None,None]*X0[None,:,None]*x0[None,None,:])
    cin = torch.exp((0.5j*k/z)[:,None,None]*(x0[None,:,None]**2+x0[None,None,:]**2))
    cout = torch.exp((0.5j*k/z)[:,None,None]*(X0[None,:,None]**2+X0[None,None,:]**2))
    original = torch.matmul(torch.matmul(kernel,f*cin),kernel.transpose(-1,-2))*cout*(dx**2/(1j*wl[:,None,None]*z))
    updated,_ = propagate_to_detector_fresnel(f, wl, dx, z, M, width)
    compare('square Fresnel backward compatibility', updated, original)
    # Sphere still accepts old transfer-function N argument.
    legacy = make_transfer_function_batch(wl, dx, N=N, z=dx)
    rectangular = make_transfer_function_batch(wl, dx, Ny=N, Nx=N, z=dx)
    compare('square transfer-function backward compatibility', rectangular, legacy)
    print('PASS Test 38 (functional tests; NOT a resolution convergence validation)')

if __name__ == '__main__':
    main()
