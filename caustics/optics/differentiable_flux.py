"""Differentiable, *geometric* facet-flux rasterizer (Rune Studio Update 1C).

Each planar exit facet maps affinely to a triangle on the detector. The
illuminated source XY area is distributed by exact (piecewise differentiable)
triangle/square overlap. No ray sampling, Gaussian blur, soft silhouettes or
bilinear splatting are used. Torch autograd differentiates Snell projection,
polygon intersection and the flux ratio with respect to vertex heights.

This is piecewise smooth: integer pixel candidate lists and polygon topology
are detached, as they are constant locally except at pixel-edge crossings.
The per-cell overlap geometry remains in the autograd graph. Test gradients
well inside and near edge events; at exact events the derivative need not exist.

Inputs: xyz in meters, +Z collimated illumination, flat entrance, glass->air.
Output: bottom-up [y,x] array of incident-source-normalized captured flux.
See optics.flux_render for the independent NumPy reference implementation.
"""
from __future__ import annotations


def _clip(poly, count, axis, bound, greater):
    """Vectorized Sutherland-Hodgman against one cell edge.

    poly [N,8,2] contains the first ``count`` polygon vertices in order;
    maximum seven output vertices for triangle clipped by rectangle.
    Using scatter_add rather than in-place writes keeps all derivatives.
    """
    import torch
    n, capacity, _ = poly.shape
    idx = torch.arange(capacity, device=poly.device)[None, :].expand(n, -1)
    active = idx < count[:, None]
    previous_index = torch.where(idx == 0, count[:, None]-1, idx-1).clamp(0,capacity-1)
    previous = poly.gather(1, previous_index[..., None].expand(-1,-1,2))
    current = poly
    dp = previous[...,axis] - bound[:,None]
    dc = current[...,axis] - bound[:,None]
    was_inside = (dp >= 0) if greater else (dp <= 0)
    is_inside = (dc >= 0) if greater else (dc <= 0)
    entering = active & ~was_inside & is_inside
    leaving = active & was_inside & ~is_inside
    crossing = entering | leaving
    denominator = current[...,axis] - previous[...,axis]
    safe = torch.where(crossing, denominator, torch.ones_like(denominator))
    # When crossing, denominator is nonzero except to roundoff.
    t = torch.where(crossing, (bound[:,None] - previous[...,axis])/safe,
                    torch.zeros_like(denominator))
    intersection = previous + t[...,None]*(current-previous)
    first_valid = active & (crossing | is_inside)
    second_valid = entering
    first_value = torch.where(crossing[...,None], intersection, current)
    # Each original edge yields 0, 1, or 2 output vertices, in CCW order.
    amount = first_valid.long() + second_valid.long()
    starts = torch.cumsum(amount,dim=1) - amount
    output_count = amount.sum(dim=1)
    if bool((output_count>capacity).any().item()):
        raise RuntimeError('Polygon clip exceeded fixed vertex capacity')
    out = torch.zeros_like(poly)
    pos0 = starts.clamp(max=capacity-1)
    pos1 = (starts+1).clamp(max=capacity-1)
    out = out.scatter_add(1,pos0[...,None].expand(-1,-1,2),
                          first_value * first_valid[...,None])
    out = out.scatter_add(1,pos1[...,None].expand(-1,-1,2),
                          current * second_valid[...,None])
    return out, output_count


def _polygon_areas(poly, count):
    import torch
    n,capacity,_=poly.shape
    idx=torch.arange(capacity,device=poly.device)[None,:].expand(n,-1)
    next_idx=torch.where(idx+1 < count[:,None], idx+1, torch.zeros_like(idx))
    q=poly.gather(1,next_idx[...,None].expand(-1,-1,2))
    cross=poly[...,0]*q[...,1]-poly[...,1]*q[...,0]
    signed=(cross * (idx<count[:,None])).sum(dim=1)
    return .5 * torch.abs(signed)


def overlap_area(triangles, pixels_x, pixels_y):
    """Exact pixel-overlap area (in pixel²) for projected triangles [N,3,2].

    Triangle coordinates may be clockwise or counter-clockwise; the result is
    nonnegative. Finite gradients exist away from topology changes.
    """
    import torch
    if triangles.ndim!=3 or triangles.shape[1:]!=(3,2):
        raise ValueError('Expected triangles [N,3,2]')
    n=triangles.shape[0]
    if pixels_x.shape!=(n,) or pixels_y.shape!=(n,):
        raise ValueError('Cell-coordinate shape mismatch')
    if n==0:
        return triangles.new_zeros((0,))
    poly=torch.cat((triangles,triangles.new_zeros((n,5,2))),dim=1)
    count=torch.full((n,),3,dtype=torch.long,device=triangles.device)
    for axis,bound,greater in ((0,pixels_x,True),(0,pixels_x+1,False),
                               (1,pixels_y,True),(1,pixels_y+1,False)):
        poly,count=_clip(poly,count,axis,bound,greater)
    return _polygon_areas(poly,count)


def projected_triangles(vertices, faces, *, distance_m, columns, rows,
                        width_m,height_m,n_glass):
    """Torch Snell map of faceted glass to detector pixel coordinates.

    Returns footprint, positive projected area, XY face area and ray slope.
    Invalid/non-invertible geometry raises rather than silently dropping light.
    """
    import torch
    triangle=vertices[faces]
    cross=torch.linalg.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
    source_area=.5*cross[:,2]
    if bool((source_area<=0).any().item()):
        raise ValueError('Folded/degenerate XY facet')
    normal=cross/torch.linalg.vector_norm(cross,dim=1).clamp_min(1e-20)[:,None]
    cos=normal[:,2]
    tangent=torch.tensor((0.,0.,1.),dtype=vertices.dtype,device=vertices.device)-cos[:,None]*normal
    k=1.0-n_glass**2*(tangent*tangent).sum(dim=1)
    if bool(((k<=1e-12)|(cos<=0)|(triangle[:,:,2].max(dim=1).values>=distance_m)).any().item()):
        raise ValueError('Invalid facet: total internal reflection, negative normal or surface past detector')
    ray=n_glass*tangent+torch.sqrt(k)[:,None]*normal
    if bool((ray[:,2]<=1e-10).any().item()):
        raise ValueError('Invalid facet: refracted ray does not advance toward screen')
    slope=ray[:,:2]/ray[:,2,None]
    scale=vertices.new_tensor((columns/width_m,rows/height_m))
    screen=triangle[:,:,:2] + (distance_m-triangle[:,:,2,None])*slope[:,None,:]
    projected=screen*scale
    u=projected[:,1]-projected[:,0]
    v=projected[:,2]-projected[:,0]
    area=.5*torch.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    if bool(((area < 1e-12)|(~torch.isfinite(area))).any().item()):
        raise ValueError('Singular projected facet area')
    return projected,area,source_area,screen.mean(dim=1)


def _candidate_pixels(tri, cols, rows, cap):
    """Find intersected pixel candidates, detached only at discrete cell IDs.

    Add a one-cell guard around every bbox to prevent missing a gradient when
    a triangle expands into a neighboring pixel under a small parameter step.
    """
    import numpy as np
    arr=tri.detach().cpu().numpy()
    xlo=np.maximum(0,np.floor(arr[:,:,0].min(axis=1)).astype(np.int64)-1)
    xhi=np.minimum(cols-1,np.ceil(arr[:,:,0].max(axis=1)).astype(np.int64))
    ylo=np.maximum(0,np.floor(arr[:,:,1].min(axis=1)).astype(np.int64)-1)
    yhi=np.minimum(rows-1,np.ceil(arr[:,:,1].max(axis=1)).astype(np.int64))
    wx=np.maximum(0,xhi-xlo+1); wy=np.maximum(0,yhi-ylo+1)
    counts=wx*wy
    if len(counts) and counts.max()>cap:
        raise ValueError(f'Projected facet exceeds max-cells-per-face={cap}; inspect geometry')
    total=int(counts.sum())
    if total==0:
        return np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64)
    source=np.repeat(np.arange(len(counts),dtype=np.int64),counts)
    starts=np.cumsum(counts)-counts
    offset=np.arange(total,dtype=np.int64)-np.repeat(starts,counts)
    x=xlo[source]+offset%wx[source]
    y=ylo[source]+offset//wx[source]
    return source,x,y


def render_flux_torch(vertices, faces, *, distance_m,width_m,height_m,
                      columns,rows,n_glass=1.4585,face_batch_size=1024,
                      pixel_batch_size=8192,max_cells_per_face=16384,
                      checkpoint=False,backend="torch"):
    """Exact differentiable flux, with batch-chunked intermediate memory.

    vertices [V,3] torch tensor, faces [F,3] long tensor, same device.
    Each face gets fraction XY area / all face XY areas. Returns a dict with
    image [rows,columns], captured fraction, and smooth offscreen penalty.
    Reverse-mode through render() requires meaningful surface-height changes.
    """
    import torch
    from torch.utils.checkpoint import checkpoint as checkpoint_op
    if backend not in ('numba','torch'):
        raise ValueError('Unknown exact flux backend')
    if len(faces)==0 or face_batch_size<1 or pixel_batch_size<1:
        raise ValueError('Invalid batch size or empty face list')
    if not (0<width_m and 0<height_m and distance_m>0 and 1<n_glass<3):
        raise ValueError('Invalid physical configuration')
    # Source distribution is invariant to height-only adjustments; source XY
    # areas are nevertheless computed each render to preserve exact semantics.
    with torch.no_grad():
        tri_xy=vertices[:, :2][faces]
        d0=tri_xy[:,1]-tri_xy[:,0]; d1=tri_xy[:,2]-tri_xy[:,0]
        src_area=.5*(d0[:,0]*d1[:,1]-d0[:,1]*d1[:,0])
        if bool((src_area<=0).any().item()):
            raise ValueError('Invalid source-face winding or area')
        incident=src_area.sum()
    histogram=vertices.new_zeros((rows*columns,))
    penalty=vertices.new_zeros(())
    for start in range(0,len(faces),face_batch_size):
        f=faces[start:start+face_batch_size]
        def batch(z, f=f):
            # z is complete vertex array; all reads maintain sparse gradients.
            footprint, area,source,center=projected_triangles(z,f,
                distance_m=distance_m,columns=columns,rows=rows,
                width_m=width_m,height_m=height_m,n_glass=n_glass)
            if backend=='numba':
                from optics.flux_numba import rasterize
                contribution=rasterize(footprint,source.detach()/incident,columns,rows,max_cells_per_face)
            else:
                ids,x,y=_candidate_pixels(footprint,columns,rows,max_cells_per_face)
                if len(ids)==0:
                    contribution=z.new_zeros((rows*columns,))
                else:
                    # Chunk by CELL pairs (not only faces) to bound clipping graph.
                    contribution=z.new_zeros((rows*columns,))
                    for i in range(0,len(ids),pixel_batch_size):
                        sl=slice(i,i+pixel_batch_size)
                        source_index=torch.as_tensor(ids[sl],device=z.device,dtype=torch.long)
                        px=torch.as_tensor(x[sl],device=z.device,dtype=z.dtype)
                        py=torch.as_tensor(y[sl],device=z.device,dtype=z.dtype)
                        areas=overlap_area(footprint[source_index],px,py)
                        fractions=(source[source_index].detach()/incident)*(areas/area[source_index])
                        cell=(py.long()*columns+px.long())
                        contribution=contribution.index_add(0,cell,fractions)
            # An off-screen facet needs a position gradient even when its
            # triangle does not intersect any detector pixels.
            xc=center[:,0]/width_m;yc=center[:,1]/height_m
            dist=(torch.nn.functional.relu(-xc).square()+torch.nn.functional.relu(xc-1).square()+
                  torch.nn.functional.relu(-yc).square()+torch.nn.functional.relu(yc-1).square())
            offscreen=(torch.sqrt(1+dist)-1)*(source/incident)
            return contribution.reshape(rows*columns),offscreen.sum()
        if checkpoint and backend=='torch' and torch.is_grad_enabled() and vertices.requires_grad:
            flux,pen=checkpoint_op(batch,vertices,use_reentrant=False)
        else:
            flux,pen=batch(vertices)
        histogram=histogram+flux
        penalty=penalty+pen
    captured=histogram.sum()
    return {'image':histogram.reshape(rows,columns),'captured_fraction':captured,
            'offscreen_penalty':penalty}
