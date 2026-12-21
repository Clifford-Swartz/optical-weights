"""Fixed, calibration-selected outlier bypass around existing compiled tiles.

Selected columns are evaluated digitally using stored model weights. The SAME
columns are zeroed BEFORE each optical input's absmax quantization. No full dense
digital correction or validation-dependent fitting is performed. Reported MAC
fractions describe a sparse implementation, not measured hardware speed/energy.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from .noise import apply_dac


class HybridInputLinear(nn.Module):
    def __init__(self, optical, indices, weight_columns, bias=None):
        super().__init__()
        self.optical=optical
        self.in_features=optical.in_features
        self.out_features=optical.out_features
        self.register_buffer('indices',indices.long())
        self.register_buffer('weight_columns',weight_columns.float())
        self.register_buffer('bias',None if bias is None else bias.detach().float())

    def forward(self,x):
        y=self.optical(x)
        if self.indices.numel():
            y=y+F.linear(x.index_select(-1,self.indices).float(),self.weight_columns).to(y.dtype)
        if self.bias is not None:y=y+self.bias.to(y.dtype)
        return y


def build_hybrid_input(part, weight, calibration, bits=6, bypass_fraction=.005, bias=None):
    from models.swap import OpticalLinear
    if part.encoding!='signed' or part.residual is not None:
        raise ValueError('supports signed frozen optical tiles without another digital residual')
    if not 0<=bypass_fraction<1 or bits not in (0,4,6,8):
        raise ValueError('invalid encoder configuration')
    W=weight.detach().cpu().double();X=calibration.detach().cpu().double()
    if X.ndim!=2 or X.shape[1]!=part.N or W.shape!=(part.M,part.N):
        raise ValueError('calibration / weight shape mismatch')
    n=math.ceil(part.N*bypass_fraction)
    indices=torch.argsort(X.square().mean(0),descending=True)[:n]
    specs=[];masks=[]
    for tile in part.tiles:
        r,c,m,inn=(int(tile[k]) for k in ('r0','c0','m','n'))
        mask=torch.ones(inn,dtype=torch.float64)
        local=indices[(indices>=c)&(indices<c+inn)]-c;mask[local]=0
        z=X[:,c:c+inn]*mask
        target=z@W[r:r+m,c:c+inn].T
        zq=apply_dac(z,bits,True) if bits else z
        C=tile['C'].detach().cpu().to(torch.complex128)
        y=zq@C.real.T
        den=y.square().sum()
        if den<=0:raise ValueError('zero remaining optical calibration signal')
        gain=float((y*target).sum()/den)
        specs.append(dict(r0=r,c0=c,C=C,scale=gain,encoding='signed'))
        masks.append(mask.float())
    optical=OpticalLinear(specs,in_features=part.N,out_features=part.M)
    for i,mask in enumerate(masks):
        optical.register_buffer(f'input_mask{i}',mask)
        def encode(z,owner=optical,index=i,b=bits):
            z=z*getattr(owner,f'input_mask{index}')
            return apply_dac(z,b,True) if b else z
        optical._tiles[i].dac=encode
    module=HybridInputLinear(optical,indices,W[:,indices],bias)
    return module,dict(input_bits=bits,bypassed_channels=n,input_channels=part.N,
                       indices=indices.tolist(),digital_mac_fraction=n/part.N,
                       digital_macs=n*part.M,digital_weight_bytes_bf16=n*part.M*2,
                       calibration_vectors=len(X),calibration_split='train only')
