"""XY-aware exact differentiable projected-face flux for the paper solver.

This module deliberately does NOT edit Update 1C: its Numba rasterizer had
no gradient for input face flux because 1C optimized only z. Here face flux
is source XY area / aperture, so both the projected footprint and its flux
weight must be differentiated. Uses 1C's validated clipping kernels.
"""
from __future__ import annotations
import numpy as np
from numba import njit
import torch
from optics.flux_numba import _forward_impl, _backward_impl, _bbox, _area_and_gradient, _clip_overlap
from optics.differentiable_flux import projected_triangles

@njit(cache=True)
def _weight_vjp(triangles, upstream, cols, rows):
    partial = np.zeros(len(triangles), np.float64)
    for i in range(len(triangles)):
        triangle = triangles[i]
        area, _ = _area_and_gradient(triangle)
        if area < 1e-12:
            continue
        xl,xh,yl,yh = _bbox(triangle, cols, rows)
        for y in range(yl,yh+1):
            for x in range(xl,xh+1):
                if upstream[y,x] == 0:
                    continue
                area_piece, _ = _clip_overlap(triangle,x,y,False)
                partial[i] += upstream[y,x]*area_piece/area
    return partial

class _RasterWithFluxWeights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, footprints, weights, cols: int, rows: int, cap: int):
        if footprints.dtype != torch.float64 or footprints.device.type != 'cpu':
            raise ValueError('Research XY renderer requires CPU float64')
        pts = footprints.detach().contiguous().numpy()
        masses = weights.detach().contiguous().numpy()
        image, bad = _forward_impl(pts,masses,cols,rows,cap)
        if bad != 0:
            raise ValueError(f'Invalid projected footprint or oversized pixel coverage at face {abs(bad)-1}')
        ctx.save_for_backward(footprints,weights)
        ctx.cols,ctx.rows,ctx.cap = cols,rows,cap
        return torch.from_numpy(image)

    @staticmethod
    def backward(ctx, upstream):
        footprints,weights = ctx.saved_tensors
        a = footprints.detach().contiguous().numpy()
        b = weights.detach().contiguous().numpy()
        d = upstream.detach().contiguous().numpy()
        dg = _backward_impl(a,b,d,ctx.cols,ctx.rows,ctx.cap)
        dw = _weight_vjp(a,d,ctx.cols,ctx.rows)
        return torch.from_numpy(dg),torch.from_numpy(dw),None,None,None


def physical_footprints(vertices, faces, *, distance_m, width_m, height_m, n_glass, columns, rows):
    image_triangles, image_areas, source_areas, centroids = projected_triangles(
        vertices,faces,distance_m=distance_m,width_m=width_m,height_m=height_m,
        n_glass=n_glass,columns=columns,rows=rows)
    weights = source_areas / (width_m*height_m)
    return image_triangles,image_areas,weights,centroids


def xy_flux_image(vertices,faces,*,distance_m,width_m,height_m,n_glass,columns,rows,cap=16384):
    footprints,_,weights,centers = physical_footprints(
        vertices,faces,distance_m=distance_m,width_m=width_m,height_m=height_m,
        n_glass=n_glass,columns=columns,rows=rows)
    flux = _RasterWithFluxWeights.apply(footprints,weights,columns,rows,cap)
    return flux,footprints,weights,centers
