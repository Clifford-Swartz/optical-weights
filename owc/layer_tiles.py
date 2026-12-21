"""Full-layer tile manifests, resource counts, and covariance-weighted probes.

The probe factor uses the uncentered second moment, retaining nonzero activation
means. At full rank its normalized least-squares objective equals the complete
training activation objective. Truncation is a measured training approximation;
acceptance always uses reference optics and ordinary held-out activations.
"""
import math
import torch

NAMES=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
INPUT_KEYS={'q_proj':'attn_in','k_proj':'attn_in','v_proj':'attn_in','o_proj':'o_in',
            'gate_proj':'mlp_in','up_proj':'mlp_in','down_proj':'down_in'}


def tile_manifest(shapes,tile=64):
    result=[]
    for name in NAMES:
        m,n=shapes[name]
        if m%tile or n%tile:raise ValueError('this layer protocol requires complete equal-sized tiles')
        for r in range(0,m,tile):
            for c in range(0,n,tile):result.append(dict(id=len(result),name=name,row=r,col=c,m=tile,n=tile))
    return result


def layer_resources(shapes,tile=64,plates=4):
    manifest=tile_manifest(shapes,tile);weights=sum(m*n for m,n in shapes.values())
    outputs=sum(m for m,n in shapes.values())
    distinct={INPUT_KEYS[name]:n for name,(m,n) in shapes.items()}
    return dict(projections=len(shapes),tiles=len(manifest),weights=weights,phase_features=plates*weights,
                plate_regions=plates*len(manifest),scalar_detector_results=tile*len(manifest),
                scalar_adc_values_after_analog_accumulation=outputs,
                digital_additions=sum(m*(n//tile-1) for m,n in shapes.values()),
                post_readout_gain_multiplications=tile*len(manifest),
                distinct_activation_scalars_with_input_reuse=sum(distinct.values()),
                launch_channel_values=tile*len(manifest),physical_encoder_modes_if_shared=tile)


def activation_modes(x,rank):
    if x.ndim!=2 or rank<1 or rank>x.shape[1] or not torch.isfinite(x).all():raise ValueError('invalid activation factorization')
    value=x.detach().to(dtype=torch.float64,device='cpu');h=value.T@value/len(value)
    vals,vecs=torch.linalg.eigh(h);order=torch.argsort(vals,descending=True);vals=vals[order].clamp_min(0);vecs=vecs[:,order]
    total=vals.sum()
    if total<=0:raise ValueError('zero-energy activation slice cannot define a training objective')
    modes=vals[:rank].sqrt()[:,None]*vecs[:,:rank].T
    return modes,dict(rank=rank,energy_fraction=float(vals[:rank].sum()/total),
                      rank_99=int(torch.searchsorted(vals.cumsum(0)/total,torch.tensor(.99)).item()+1),
                      rank_999=int(torch.searchsorted(vals.cumsum(0)/total,torch.tensor(.999)).item()+1))
