import sys, tempfile, pathlib, shutil, torch
root=pathlib.Path(tempfile.mkdtemp()); pkg=root/'optics'; pkg.mkdir(); (pkg/'__init__.py').write_text('')
for src,dst in [('split_step_updated.py','split_step.py'),('observation_updated.py','observation.py'),('targets_updated.py','targets.py'),('base.py','base.py')]: shutil.copy('/mnt/data/'+src,pkg/dst)
sys.path.insert(0,str(root))
from optics.observation import discover_observation_region
from optics.targets import vertical_line_on_region, integrated_target_power
from optics.split_step import propagate,make_transfer_function_batch,propagate_reference_plus_scattered
class Vol:
    grid_shape=(4,64,64); object_shape=(4,16,16)
    entrance_coordinates=torch.meshgrid((torch.arange(64,dtype=torch.float64)-31.5)*1e-5,(torch.arange(64,dtype=torch.float64)-31.5)*1e-5,indexing='ij')
class Ill:
    def generate_fields(self,volume,wavelengths,theta_x,theta_y):
        return torch.ones((len(wavelengths),64,64),dtype=torch.complex128)
class Solver:
    def forward(self,*,illumination,volume,voxel_size,num_samples,**kwargs):
        wl=torch.full((num_samples,),532e-9,dtype=torch.float64)
        inc=illumination.generate_fields(volume,wl,None,None)
        air=propagate(inc,make_transfer_function_batch(wl,voxel_size,64,voxel_size)**4)
        yy,xx=volume.entrance_coordinates
        scat=0.1*torch.exp(-(xx**2+yy**2)/(2*(6e-5)**2))
        return {'fields':air+scat[None], 'wavelengths':wl,'theta_x':torch.zeros_like(wl),'theta_y':torch.zeros_like(wl),'weights':torch.ones_like(wl)/num_samples}
region=discover_observation_region(Solver(),torch.zeros(1),1e-5,Ill(),Vol(),1.5,1,batch_size=1,discovery_pixels=64,final_pixels=64,strict=False)
print('region',region)
t=vertical_line_on_region(region,sigma_m=.002,target_power_watts=1e-6)
assert abs(integrated_target_power(t,region).item()-1e-6)<1e-15
# no-object reference consistency (up to global phase)
wl=torch.tensor([532e-9],dtype=torch.float64); inc=torch.ones((1,64,64),dtype=torch.complex128)
air=propagate(inc,make_transfer_function_batch(wl,1e-5,64,1e-5)**4)
out,_=propagate_reference_plus_scattered(air,inc,wl,torch.zeros_like(wl),torch.zeros_like(wl),1e-5,4e-5,1.5,64,.03)
assert torch.allclose(out.abs().square(),torch.ones_like(out.real),atol=1e-8)
print('PASS: no-object plane wave, region construction, target physical power')
