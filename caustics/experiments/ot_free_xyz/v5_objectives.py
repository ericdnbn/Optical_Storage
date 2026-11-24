"""V5 versioned optical scores and differentiable structural/photometric training.

All image arrays are incident-flux normalized; indices are comparative
heuristics, not percentage-of-physical-correctness measures. No OT mapping.
"""
from __future__ import annotations
import numpy as np

DUAL_VERSION='rune-flux-structure-photo-v3'
V4_VERSION='rune-flux-edge-background-v2'
# 30% structural, 70% photometric. Fraction weights sum to 1.
DUAL_WEIGHTS={'edge':.20,'highpass':.10,'raw':.30,
              'distribution':.10,'bright_delivery':.20,'background':.10}


def _unit_corr(v):
    if v is None or not np.isfinite(v):return 0.
    return float(np.clip(v,0.,1.))


def score_dual_from_v4(v4_metrics):
    """Recompute new score from independent forward-only V4 measurements.

    V4 raw intensity and correlation metrics MUST NOT be drawn from the
    differentiable optimizer. An explicit brightness mask is defined by V4.
    """
    m=v4_metrics
    required=('edge','raw','highpass','tv_distance','capture',
              'background_excess_incident_fraction',
              'bright_feature_flux_incident_fraction',
              'bright_feature_target_flux_fraction')
    if any(k not in m for k in required):
        raise ValueError('Independent flux diagnostics missing for dual index')
    capture=float(m['capture'])
    desired=max(1e-12,float(m['bright_feature_target_flux_fraction']))
    actual=float(m['bright_feature_flux_incident_fraction'])
    bright_quality=float(np.clip(1.-abs(actual-desired)/desired,0.,1.))
    values={
        'edge':_unit_corr(m['edge']),'highpass':_unit_corr(m['highpass']),
        'raw':_unit_corr(m['raw']),
        'distribution':float(np.clip(1.-float(m['tv_distance']),0.,1.)),
        'bright_delivery':bright_quality,
        'background':float(np.clip(1.-float(m['background_excess_incident_fraction']),0.,1.)),
    }
    structural=(DUAL_WEIGHTS['edge']*values['edge']+DUAL_WEIGHTS['highpass']*values['highpass'])/.30
    photometric=sum(DUAL_WEIGHTS[k]*values[k] for k in
                    ('raw','distribution','bright_delivery','background'))/.70
    index=100.*(.30*structural+.70*photometric)
    return {'index':index,'index_version':DUAL_VERSION,'structure_score':100*structural,
            'photometric_score':100*photometric,'components':values,
            'index_weights':DUAL_WEIGHTS.copy(),'capture_fraction':capture,
            'bright_delivery_ratio':actual/desired,
            'physical_capture_note':'Capture is separately reported, and is penalized in training; it is not hidden within the two sub-index weights'}


def all_scores(image,target):
    from experiments.ot_free_xyz.v3 import official_score
    m=official_score(image,target)
    return {'dual_v3':score_dual_from_v4(m),'v4_edge_background':m,
            'legacy_v1_index':m['legacy_index'],
            'independent_forward_model':'independent_forward_only_triangle_flux'}


def training_terms(pred,target, *, objective_kind='dual'):
    """Normalized image-space losses, pred/target each in incident units.

    Torch input is projected image with sum approximately capture fraction.
    Uses smooth soft bright-region weighting to remain differentiable. V4
    baseline uses the historical V4 objective formula in optimize.py.
    """
    import torch
    import torch.nn.functional as F
    if objective_kind!='dual':raise ValueError('Unknown V5 loss type')
    t=target/(target.sum().clamp_min(1e-15))
    p=pred
    nt=t.numel()
    pp=p*nt;tt=t*nt
    def corr(x,y):
        a=(x-x.mean()).reshape(-1);b=(y-y.mean()).reshape(-1)
        return (a*b).sum()/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)).clamp_min(1e-12)
    raw=corr(pp,tt)
    def edges(a):
        return torch.cat(((a[:,1:]-a[:,:-1]).reshape(-1),
                          (a[1:,:]-a[:-1,:]).reshape(-1)))
    e_corr=corr(edges(pp),edges(tt))
    def highpass(a):
        return a-F.avg_pool2d(a[None,None],5,1,2)[0,0]
    h_corr=corr(highpass(pp),highpass(tt))
    structure=(.20*torch.clamp((1-e_corr)/2,0,1)+
               .10*torch.clamp((1-h_corr)/2,0,1))/.30
    # Smooth intensity agreement, bounded and normalized by mean target intensity.
    pixel=F.smooth_l1_loss(pp,tt,beta=.5)
    pixel_norm=pixel/(1.+pixel)
    # Soft target brightness region; transition centered at 15% target peak.
    threshold=tt.amin()+.15*(tt.amax()-tt.amin())
    softness=(.03*(tt.amax()-tt.amin())).clamp_min(1e-8)
    bright_mask=torch.sigmoid((tt-threshold)/softness)
    bright_expected=(t*bright_mask).sum().clamp_min(1e-8)
    bright_received=(p*bright_mask).sum()
    bright_deficit=torch.abs(bright_expected-bright_received)/bright_expected
    dark=1-bright_mask
    dark_excess=(F.relu(p-t)*dark).sum()
    photo=(.35*torch.clamp((1-raw)/2,0,1)+.25*pixel_norm+
           .25*bright_deficit+.15*dark_excess)
    capture=p.sum()
    return .30*structure+.70*photo,{
        'structure_loss':structure,'photometric_loss':photo,'raw_correlation':raw,
        'edge_correlation':e_corr,'detail_correlation':h_corr,
        'pixel_loss':pixel_norm,'bright_delivery_deficit':bright_deficit,
        'background_excess':dark_excess,'capture':capture,
    }
