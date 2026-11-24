"""Paper-derived per-face Weingarten and geometric barrier energies (not copied source).

Equations 8-18 in Sun, Deng & Zhang, TOG 2025. Uses a scalar length unit
so dimensions/energy weights are comparable across physical aperture sizes.
"""
from __future__ import annotations
import numpy as np
import torch


def topology(faces, n_vertices):
    """Unique interior face pairs and vertex neighbor lists of a triangle mesh."""
    edge_to_faces={}
    vertex_neighbors=[set() for _ in range(n_vertices)]
    for fi,(a,b,c) in enumerate(np.asarray(faces,dtype=int)):
        for i,j in ((a,b),(b,c),(c,a)):
            edge_to_faces.setdefault(tuple(sorted((int(i),int(j)))),[]).append(fi)
            vertex_neighbors[int(i)].add(int(j));vertex_neighbors[int(j)].add(int(i))
    neighbors=np.asarray([f for f in edge_to_faces.values() if len(f)==2],dtype=np.int64)
    if not len(neighbors):neighbors=np.empty((0,2),dtype=np.int64)
    vertex_src=[];vertex_dst=[]
    for i,group in enumerate(vertex_neighbors):
        for j in sorted(group):vertex_src.append(i);vertex_dst.append(j)
    return (torch.as_tensor(neighbors,dtype=torch.long),
            torch.as_tensor(vertex_src,dtype=torch.long),
            torch.as_tensor(vertex_dst,dtype=torch.long))


def signed_source_areas(vertices,faces,width_m,height_m):
    xy=vertices[faces,:2]
    d=xy[:,1]-xy[:,0];e=xy[:,2]-xy[:,0]
    return (d[:,0]*e[:,1]-d[:,1]*e[:,0])/(2*width_m*height_m)


def geometric_barriers(vertices,faces,initial_source_area,*,width_m,height_m,n_glass):
    """Paper area barrier (8), TIR barrier (9). Invalid geometry is rejected."""
    areas=signed_source_areas(vertices,faces,width_m,height_m)
    eps1=initial_source_area.min()*0.08
    eps2=initial_source_area.min()*0.45
    if bool((areas<=eps1).any().item()):
        raise ValueError('Signed XY triangle area violates orientation barrier')
    active=areas<eps2
    penalty=torch.where(active,((eps2-eps1)/(areas-eps1)-1).square(),areas.new_zeros(()))
    tri=vertices[faces]
    cross=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n=cross/torch.linalg.vector_norm(cross,dim=1)[:,None]
    k=1-n_glass**2*(1-n[:,2].square())
    if bool((k<=1e-6).any().item()):raise ValueError('Total internal reflection / barrier domain exceeded')
    return penalty.sum()+(1/k).sum(),{'min_area':areas.min(),'min_snell_radicand':k.min()}


def weingarten_energy(vertices,faces,M,edge_pairs,neighbors_src,neighbors_dst,
                       *,nu,scale_length,width_m,height_m,tau1=3.0,tau2=.2):
    """E_face + tau1*E_edge + tau2*E_lap with 3 symmetric M entries/face."""
    tri=vertices[faces] / scale_length
    cross=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=.5*torch.linalg.vector_norm(cross,dim=1)
    n=cross/torch.linalg.vector_norm(cross,dim=1)[:,None]
    e1=(tri[:,1]-tri[:,0]);e1=e1/torch.linalg.vector_norm(e1,dim=1)[:,None]
    e2=torch.linalg.cross(n,e1)
    basis=torch.stack((e1,e2),dim=2) # [F,3,2]
    centroids=tri.mean(dim=1)
    mat=torch.stack((M[:,0],M[:,2],M[:,2],M[:,1]),dim=1).reshape(-1,2,2)
    face_term=(((M[:,0]+M[:,1])*.5).square()*area).sum()
    if len(edge_pairs):
        i,j=edge_pairs[:,0],edge_pairs[:,1]
        def delta(src,dst):
            displacement=centroids[dst]-centroids[src]
            diff=n[dst]-n[src]
            d=torch.einsum('fji,fj->fi',basis[src],displacement)
            q=torch.einsum('fji,fj->fi',basis[src],diff)
            estimated=torch.einsum('fij,fj->fi',mat[src],d)
            return ((estimated-q)**2).sum(dim=1)/d.square().sum(dim=1).clamp_min(1e-14)
        h=delta(i,j)+delta(j,i)
        edge_term=(1-torch.exp(-h/(2*nu*nu))).sum()
    else:edge_term=face_term.new_zeros(())
    # Uniform-weight graph Laplacian restricted to the interior mesh vertices.
    xx=vertices[:,:2]/vertices.new_tensor((width_m,height_m))
    sizes=torch.bincount(neighbors_src,minlength=len(vertices)).to(xx.dtype)
    accum=torch.zeros_like(xx).index_add(0,neighbors_src,xx[neighbors_dst])
    interior=(xx[:,0]>1e-8)&(xx[:,0]<1-1e-8)&(xx[:,1]>1e-8)&(xx[:,1]<1-1e-8)
    lap=(((xx-accum/sizes.clamp_min(1)[:,None])**2).sum(dim=1)*interior).sum()
    total=face_term+tau1*edge_term+tau2*lap
    return total,{'face':face_term,'edge':edge_term,'lap':lap}
