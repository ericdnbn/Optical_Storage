"""Run: python test_33_reference_scattered.py"""
import importlib.util, sys, types
from pathlib import Path
import torch
package=types.ModuleType('_testoptics'); package.__path__=[]
base=types.ModuleType('_testoptics.base'); base.OpticalSolver=type('OpticalSolver',(),{})
sys.modules[package.__name__]=package;sys.modules[base.__name__]=base
spec=importlib.util.spec_from_file_location('_testoptics.split_step',Path(__file__).with_name('split_step_reference_scattered.py'))
ss=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ss;spec.loader.exec_module(ss)
N=24;dx=10e-6;dz=dx;z=0.5;wl=torch.tensor([532e-9],dtype=torch.float64)
tx=torch.zeros(1,dtype=torch.float64);ty=tx.clone();ones=torch.ones((1,N,N),dtype=torch.complex128)
H=ss.make_transfer_function_batch(wl,dx,N,dx)
air=ss.propagate(ones,H**6)
res,meta=ss.propagate_reference_plus_scattered(air,ones,wl,tx,ty,dx,6*dz,z,48,0.012)
assert (res.abs().square()-1).abs().max()<1e-11
assert meta['reference_scattered']
# Object-induced change survives; gradient propagates back through the field.
delta=torch.zeros_like(air.real,requires_grad=True)
obj=air*torch.exp(1j*delta)
out,_=ss.propagate_reference_plus_scattered(obj,ones,wl,tx,ty,dx,6*dz,z,48,0.012)
assert torch.max(torch.abs(out-res))<1e-11
loss=(out.abs().square()*torch.linspace(0,1,48,dtype=torch.float64)[None,None,:]).sum()
loss.backward()
assert delta.grad is not None and torch.isfinite(delta.grad).all()
# Nonzero perturbation changes intensity.
phase=torch.zeros_like(air.real);phase[:,8:16,8:16]=0.5
changed,_=ss.propagate_reference_plus_scattered(air*torch.exp(1j*phase),ones,wl,tx,ty,dx,6*dz,z,48,0.012)
assert (changed.abs().square()-1).abs().max()>1e-4
print('PASS: no-object reference, scattered perturbation, autograd, physical metadata')
# Off-axis plane-wave no-object control.
xx=(torch.arange(N,dtype=torch.float64)-(N-1)/2)*dx
for angle in [0.001,0.003]:
    tx2=torch.tensor([angle],dtype=torch.float64)
    inp=torch.exp(1j*(2*torch.pi/wl)[:,None,None]*torch.sin(tx2)[:,None,None]*xx[None,None,:]).expand(1,N,N).contiguous()
    a=ss.propagate(inp,H**6)
    result,_=ss.propagate_reference_plus_scattered(a,inp,wl,tx2,ty,dx,6*dz,z,48,0.012)
    assert (result.abs().square()-1).abs().max()<1e-11
print('PASS: off-axis reference control')
