"""OT-independent small-deflection height initializers for ideal collimated caustics.

NO optimal transport, no source-to-target mass assignment, no ray correspondences.
The default solves a linearized irradiance-continuity Poisson equation with
homogeneous Neumann boundary conditions. It is not the nonlinear inverse
problem and can fail for strongly concentrated targets; actual flux scores
choose among multiple candidate initializers.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def normalized_target(target: np.ndarray) -> np.ndarray:
    t = np.asarray(target, dtype=np.float64)
    if t.ndim != 2 or min(t.shape) < 4 or not np.all(np.isfinite(t)) or np.any(t < 0) or t.sum() <= 0:
        raise ValueError('Target must be a nonnegative finite 2D image containing some light')
    return t / t.mean()


def _neumann_poisson(rhs: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Solve Δu=rhs on a rectangular grid with reflecting (Neumann) edges.

    The method uses an even-periodic extension and a Fourier spectral solve.
    No transport map is computed or optimized. Mean RHS is projected out;
    the Neumann problem has a solution only for mean-zero RHS.
    """
    if not (dx > 0 and dy > 0):
        raise ValueError('Positive pixel pitches required')
    rhs = np.asarray(rhs, float)
    rhs = rhs - rhs.mean()
    reflected_y = np.concatenate([rhs, rhs[-2:0:-1, :]], axis=0)
    reflected = np.concatenate([reflected_y, reflected_y[:, -2:0:-1]], axis=1)
    ky = 2*np.pi*np.fft.fftfreq(reflected.shape[0], dy)
    kx = 2*np.pi*np.fft.fftfreq(reflected.shape[1], dx)
    eigen = -(ky[:, None]**2 + kx[None, :]**2)
    transformed = np.fft.fft2(reflected)
    transformed[0, 0] = 0
    eigen[0, 0] = 1.0
    answer = np.fft.ifft2(transformed/eigen).real[:rhs.shape[0], :rhs.shape[1]]
    return answer - answer.min()


def make_height_seeds(target, *, columns: int, rows: int, width_m: float,
                      height_m: float, distance_m: float, n_glass: float,
                      backing_m: float = .003, max_sag_um: float = 250,
                      max_slope: float = .12, smooth_pixels: float = 1.0,
                      lens_sag_cap_um: float = 4000.):
    """Return alternative physical heights in meters, including flat control.

    Linearization for a flat-entry, glass->air exit with normal +Z:
        detector displacement ≈ (n_glass-1)*(distance-backing)*∇z;
        I_out/I_flat ≈ 1 - (n_glass-1)*(distance-backing)*Δz.
    Hence Δz ≈ (1 - normalized_target)/[(n-1)*throw].
    This is an *irradiance PDE*, not OT. A simple height-map seed and
    inverse signs provide controls; no initializer is assumed successful.
    """
    if columns < 4 or rows < 4 or not (0 < backing_m < distance_m and
            width_m > 0 and height_m > 0 and 1 < n_glass < 3 and
            max_sag_um > 0 and max_slope > 0 and smooth_pixels >= 0):
        raise ValueError('Invalid geometry or initializer parameters')
    from PIL import Image
    tgt = normalized_target(target)
    # Resize only a *copy* for initialization; optimizer evaluates the unblurred target.
    resized = np.asarray(Image.fromarray(tgt.astype('float32')).resize(
        (columns, rows), Image.Resampling.BILINEAR), float)
    smooth = gaussian_filter(resized, smooth_pixels, mode='reflect') if smooth_pixels else resized
    dx = width_m / (columns-1); dy = height_m / (rows-1)
    q = (n_glass-1)*(distance_m-backing_m)
    rhs = (1 - smooth/smooth.mean()) / q
    poisson = _neumann_poisson(rhs, dx, dy)
    heightmap = -(smooth-smooth.mean())

    def bounded(raw):
        z = np.asarray(raw, float) - float(np.min(raw))
        gx = np.gradient(z, dx, axis=1)
        gy = np.gradient(z, dy, axis=0)
        max_gradient = float(np.hypot(gx, gy).max())
        scale = min(1., (max_sag_um * 1e-6)/max(float(np.ptp(z)),1e-25),
                    max_slope/max(max_gradient,1e-25))
        z *= scale
        return backing_m + z

    # Additional deterministic non-OT families: a coarser multiscale
    # irradiance inversion and a low-frequency Fourier/basis approximation.
    # No image-to-source point correspondence is constructed here.
    broad = gaussian_filter(resized, max(2.0, 2.5*smooth_pixels), mode='reflect')
    coarse_rhs = (1.0 - broad/broad.mean())/q
    coarse_poisson = _neumann_poisson(coarse_rhs, dx, dy)
    multiscale_poisson = .72*coarse_poisson + .28*poisson
    broad_heightmap = -(broad-broad.mean())
    # Fourier starter: low Fourier modes of the PHYSICALLY derived Poisson
    # surface, not an unrelated randomized optical pattern.
    from scipy.fft import dctn, idctn
    coeff=dctn(poisson-poisson.mean(),type=2,norm='ortho')
    kept=np.zeros_like(coeff)
    ky=min(4,rows); kx=min(4,columns)
    kept[:ky,:kx]=coeff[:ky,:kx]
    fourier=idctn(kept,type=2,norm='ortho')
    # Anisotropic global focusing initializer, based on target irradiance
    # second moments. This is NOT a source-to-target transport map.
    # Source uniform aperture has variance W^2/12, H^2/12. Estimate the
    # desired coarse magnification in each axis from output irradiance moments.
    # With a near-normal glass-to-air interface, x_screen ~ x + (n-1)L*dz/dx.
    # We derive curvature from the desired affine compression, then enforce
    # slope and sag limits on the resulting physical quadratic height field.
    from scipy.ndimage import zoom
    total=tgt/tgt.sum()
    yy_pix=(np.arange(tgt.shape[0])+.5)/tgt.shape[0]-.5
    xx_pix=(np.arange(tgt.shape[1])+.5)/tgt.shape[1]-.5
    yy_w=yy_pix[:,None]*height_m
    xx_w=xx_pix[None,:]*width_m
    meanx=float((total*xx_w).sum());meany=float((total*yy_w).sum())
    varx=float((total*(xx_w-meanx)**2).sum())
    vary=float((total*(yy_w-meany)**2).sum())
    uniform_varx=width_m**2/12.;uniform_vary=height_m**2/12.
    mx=float(np.clip(np.sqrt(varx/max(uniform_varx,1e-30)),.25,1.5))
    my=float(np.clip(np.sqrt(vary/max(uniform_vary,1e-30)),.25,1.5))
    cx=(mx-1.)/q;cy=(my-1.)/q
    xs=(np.arange(columns)/(columns-1)-.5)*width_m
    ys=(np.arange(rows)/(rows-1)-.5)*height_m
    # Shift center toward target center; limited to avoid extreme off-axis lens.
    centerx=float(np.clip(meanx,-width_m*.2,width_m*.2))
    centery=float(np.clip(meany,-height_m*.2,height_m*.2))
    quadratic=.5*cx*(xs[None,:]-centerx)**2+.5*cy*(ys[:,None]-centery)**2
    if np.ptp(quadratic)<1e-12:quadratic=xs[None,:]**2+ys[:,None]**2
    def lens_bounded(raw):
        z=np.asarray(raw,float)-float(np.min(raw))
        gx=np.gradient(z,dx,axis=1);gy=np.gradient(z,dy,axis=0)
        slope=float(np.max(np.hypot(gx,gy)))
        scale=min(1., lens_sag_cap_um*1e-6/max(float(np.ptp(z)),1e-20),
                  max_slope/max(slope,1e-20))
        return backing_m+scale*z
    return {
        'poisson': bounded(poisson),
        'poisson_inverted': bounded(-poisson),
        'heightmap': bounded(heightmap),
        'multiscale_poisson': bounded(multiscale_poisson),
        'lowpass_heightmap': bounded(broad_heightmap),
        'fourier_low_frequency': bounded(fourier),
        'quadratic_freeform': lens_bounded(quadratic),
        'flat': np.full((rows, columns), backing_m, dtype=float),
    }
