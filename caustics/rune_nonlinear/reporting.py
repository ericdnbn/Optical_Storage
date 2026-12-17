"""Independent forward evaluation for native tessellations.
NumPy Snell projection + separately implemented Numba polygon clipping.
Validated against optics.flux_render (not the training rasterizer).
No image discrepancies enter the replacement optimizer.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def clip(src,dst,n,axis,edge,greater):
    if n==0:return 0
    count=0;prev=n-1
    for j in range(n):
        a=src[prev,axis]-edge;b=src[j,axis]-edge
        ai=a>=0 if greater else a<=0;bi=b>=0 if greater else b<=0
        if ai!=bi:
            f=a/(a-b);dst[count,0]=src[prev,0]+f*(src[j,0]-src[prev,0]);dst[count,1]=src[prev,1]+f*(src[j,1]-src[prev,1]);dst[count,axis]=edge;count+=1
        if bi:
            dst[count,0]=src[j,0];dst[count,1]=src[j,1];count+=1
        prev=j
    return count

@njit(cache=True)
def area(poly,n):
    if n<3:return 0.
    a=0.;x=poly[0,0];y=poly[0,1]
    for j in range(1,n-1):a+=(poly[j,0]-x)*(poly[j+1,1]-y)-(poly[j,1]-y)*(poly[j+1,0]-x)
    return abs(a)*.5

@njit(cache=True)
def integrate(footprints,weights,rows,cols,cap):
    out=np.zeros((rows,cols),np.float64);p=np.empty((10,2));q=np.empty((10,2))
    for i in range(len(weights)):
        t=footprints[i];A=area(t,3)
        if not np.isfinite(A) or A<1e-12:return out,i,1
        xmin=max(0,int(np.floor(t[:,0].min())));xmax=min(cols-1,int(np.ceil(t[:,0].max()))-1);ymin=max(0,int(np.floor(t[:,1].min())));ymax=min(rows-1,int(np.ceil(t[:,1].max()))-1)
        if xmax<xmin or ymax<ymin:continue
        if (xmax-xmin+1)*(ymax-ymin+1)>cap:return out,i,2
        for y in range(ymin,ymax+1):
            for x in range(xmin,xmax+1):
                p[:3]=t;n=clip(p,q,3,0,x,True);n=clip(q,p,n,0,x+1,False);n=clip(p,q,n,1,y,True);n=clip(q,p,n,1,y+1,False)
                out[y,x]+=weights[i]*area(p,n)/A
    return out,-1,0

def independent_render(v,faces,*,width_m,height_m,distance_m,n_glass,detector_columns,detector_rows):
    v=np.asarray(v,np.float64);f=np.asarray(faces,np.int64);t=v[f];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);a=.5*cross[:,2]
    if not np.isfinite(t).all() or np.any(a<=0):raise ValueError('Invalid XY facets in reporting tessellation')
    n=cross/np.linalg.norm(cross,axis=1)[:,None];cos=n[:,2];tang=np.array([0.,0.,1.])-cos[:,None]*n;k=1-n_glass*n_glass*np.sum(tang*tang,axis=1)
    if np.any(k<0) or np.any(t[:,:,2]>=distance_m):raise ValueError('Invalid Snell domain in reporting tessellation')
    ray=n_glass*tang+np.sqrt(k)[:,None]*n
    if np.any(ray[:,2]<=0):raise ValueError('Nonadvancing ray in reporting tessellation')
    xy=(t[:,:,:2]+(distance_m-t[:,:,2:3])*ray[:,None,:2]/ray[:,None,2:3])*np.array([detector_columns/width_m,detector_rows/height_m]);out,i,err=integrate(xy,a/a.sum(),detector_rows,detector_columns,16384)
    if err:raise ValueError(f'Independent reporting geometry failure on facet {i}, code {err}')
    if out.sum()>1+1e-8 or out.min()<0 or not np.isfinite(out).all():raise ArithmeticError('Independent reporting energy check failed')
    return out
