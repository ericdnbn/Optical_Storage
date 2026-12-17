"""CPU-accelerated custom autograd for exact projected-triangle/pixel flux.

Numba compiles the pixel raster loops; backward differentiates the polygon
intersection *analytically* using forward-mode derivatives of each of the six
projected triangle coordinates. Non-differentiability at exact edge/topology
changes is inherent, not concealed by soft rasterization. The independent 1B
NumPy forward rasterizer must remain outside the optimization graph.

Numba is an optional runtime dependency; the pure Torch exact integrator in
``differentiable_flux.py`` is available as a slow validation fallback.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError as exc:
    raise ImportError('Fast 1C flux backend needs numba: mamba install -c conda-forge numba') from exc


@njit(cache=True)
def _area_and_gradient(t):
    a=t[1,0]-t[0,0]; b=t[1,1]-t[0,1]
    c=t[2,0]-t[0,0]; d=t[2,1]-t[0,1]
    raw=a*d-b*c
    sign=1.0 if raw>=0.0 else -1.0
    grad=np.empty(6,np.float64)
    grad[0]=.5*sign*(t[1,1]-t[2,1])
    grad[1]=.5*sign*(t[2,0]-t[1,0])
    grad[2]=.5*sign*(t[2,1]-t[0,1])
    grad[3]=.5*sign*(t[0,0]-t[2,0])
    grad[4]=.5*sign*(t[0,1]-t[1,1])
    grad[5]=.5*sign*(t[1,0]-t[0,0])
    return .5*abs(raw),grad


@njit(cache=True)
def _clip_overlap(t,x,y,derivatives):
    """Clipped area, analytical derivative w.r.t. [x0,y0,x1,y1,x2,y2]."""
    points=np.zeros((8,2),np.float64)
    dpoints=np.zeros((8,2,6),np.float64)
    points[:3,:]=t
    if derivatives:
        for vertex in range(3):
            dpoints[vertex,0,2*vertex]=1.0
            dpoints[vertex,1,2*vertex+1]=1.0
    n=3
    for clip in range(4):
        axis=0 if clip<2 else 1
        threshold=(x if clip==0 else x+1) if clip<2 else (y if clip==2 else y+1)
        keep_greater=(clip==0 or clip==2)
        nxt=np.zeros((8,2),np.float64)
        dnxt=np.zeros((8,2,6),np.float64)
        out=0
        for current in range(n):
            previous=n-1 if current==0 else current-1
            oldval=points[previous,axis]-threshold
            newval=points[current,axis]-threshold
            old_inside=oldval>=0.0 if keep_greater else oldval<=0.0
            new_inside=newval>=0.0 if keep_greater else newval<=0.0
            if old_inside!=new_inside:
                denominator=points[current,axis]-points[previous,axis]
                if abs(denominator)>1e-30:
                    r=(threshold-points[previous,axis])/denominator
                    for component in range(2):
                        delta=points[current,component]-points[previous,component]
                        nxt[out,component]=points[previous,component]+r*delta
                        if derivatives:
                            for q in range(6):
                                denom_grad=dpoints[current,axis,q]-dpoints[previous,axis,q]
                                ratio_grad=(-dpoints[previous,axis,q]-r*denom_grad)/denominator
                                dnxt[out,component,q]=(dpoints[previous,component,q]+
                                    r*(dpoints[current,component,q]-dpoints[previous,component,q])+
                                    delta*ratio_grad)
                    out+=1
            if new_inside:
                for component in range(2):
                    nxt[out,component]=points[current,component]
                    if derivatives:
                        for q in range(6):
                            dnxt[out,component,q]=dpoints[current,component,q]
                out+=1
        points=nxt
        dpoints=dnxt
        n=out
        if n<3:
            return 0.0,np.zeros(6,np.float64)
    signed=0.0
    gradient=np.zeros(6,np.float64)
    for j in range(n):
        k=0 if j==n-1 else j+1
        signed+=points[j,0]*points[k,1]-points[k,0]*points[j,1]
        if derivatives:
            for q in range(6):
                gradient[q]+=(dpoints[j,0,q]*points[k,1]+points[j,0]*dpoints[k,1,q]
                              -dpoints[k,0,q]*points[j,1]-points[k,0]*dpoints[j,1,q])
    s=1.0 if signed>=0 else -1.0
    if derivatives:
        gradient*=.5*s
    return .5*abs(signed),gradient


@njit(cache=True)
def _bbox(t,cols,rows):
    xmin=min(t[0,0],t[1,0],t[2,0]);xmax=max(t[0,0],t[1,0],t[2,0])
    ymin=min(t[0,1],t[1,1],t[2,1]);ymax=max(t[0,1],t[1,1],t[2,1])
    lo_x=max(0,int(np.floor(xmin)));hi_x=min(cols-1,int(np.ceil(xmax))-1)
    lo_y=max(0,int(np.floor(ymin)));hi_y=min(rows-1,int(np.ceil(ymax))-1)
    return lo_x,hi_x,lo_y,hi_y


@njit(cache=True)
def _forward_impl(triangles,weights,cols,rows,cap):
    hist=np.zeros((rows,cols),np.float64)
    for i in range(len(triangles)):
        tri=triangles[i]
        projected_area,_=_area_and_gradient(tri)
        if not np.isfinite(projected_area) or projected_area<1e-12:
            return hist,i+1
        xlo,xhi,ylo,yhi=_bbox(tri,cols,rows)
        if xlo>xhi or ylo>yhi:
            continue
        if (xhi-xlo+1)*(yhi-ylo+1)>cap:
            return hist,-(i+1)
        for y in range(ylo,yhi+1):
            for x in range(xlo,xhi+1):
                area,_=_clip_overlap(tri,x,y,False)
                if area>0:
                    hist[y,x]+=weights[i]*area/projected_area
    return hist,0


@njit(cache=True)
def _backward_impl(triangles,weights,upstream,cols,rows,cap):
    grad=np.zeros_like(triangles)
    for i in range(len(triangles)):
        tri=triangles[i]
        projected_area,dp=_area_and_gradient(tri)
        xlo,xhi,ylo,yhi=_bbox(tri,cols,rows)
        if xlo>xhi or ylo>yhi:
            continue
        for y in range(ylo,yhi+1):
            for x in range(xlo,xhi+1):
                if upstream[y,x]==0.0:
                    continue
                area, da=_clip_overlap(tri,x,y,True)
                if area>0.0:
                    scale=weights[i]*upstream[y,x]/projected_area
                    for q in range(6):
                        grad[i,q//2,q%2]+=scale*(da[q]-area*dp[q]/projected_area)
    return grad


def rasterize(triangles,weights,columns,rows,max_cells_per_face=16384):
    """Torch autograd function; CPU float64 only; inputs [faces,3,2], [faces]."""
    import torch
    class _Raster(torch.autograd.Function):
        @staticmethod
        def forward(ctx, projected, flux_weights):
            if projected.device.type!='cpu' or projected.dtype!=torch.float64:
                raise ValueError('Numba flux renderer currently requires CPU float64')
            if flux_weights.shape!=(len(projected),):
                raise ValueError('Mismatch in face/flux arrays')
            xyz=projected.detach().contiguous().numpy()
            wt=flux_weights.detach().contiguous().numpy()
            img,bad=_forward_impl(xyz,wt,columns,rows,max_cells_per_face)
            if bad:
                if bad>0:
                    raise ValueError(f'Degenerate projected facet {bad-1}')
                raise ValueError(f'Projected facet {-bad-1} exceeds max-cells-per-face={max_cells_per_face}')
            ctx.save_for_backward(projected,flux_weights)
            return torch.from_numpy(img)
        @staticmethod
        def backward(ctx, grad_output):
            projected,flux_weights=ctx.saved_tensors
            gradient=_backward_impl(projected.detach().contiguous().numpy(),
                flux_weights.detach().contiguous().numpy(),
                grad_output.detach().contiguous().numpy(),columns,rows,max_cells_per_face)
            return torch.from_numpy(gradient),None
    return _Raster.apply(triangles,weights)
