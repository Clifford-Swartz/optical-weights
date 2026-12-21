"""Executable frozen optical block and exact digital-complement integration.

Field normalization, sign and phase control are assumed ideal implementations of
the stated signed encoder. Runtime has no target weights or fitted corrections.
Factory calibration is explicit and never uses evaluation inputs. Timing this
software is not a prediction of optical hardware latency.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BlockSettings:
    input_bits:int=8
    adc_bits:int=8
    adc_clip_rms:float=8.
    photons:float=1000.
    reference_jitter_rad:float=.02
    read_noise:float=.25

    def validate(self):
        if self.input_bits not in (0,*range(2,17)) or self.adc_bits not in (0,*range(1,17)):
            raise ValueError('unsupported precision')
        if any(not math.isfinite(x) or x<0 for x in (self.photons,self.reference_jitter_rad,self.read_noise)):
            raise ValueError('nonnegative finite noise settings required')
        if not math.isfinite(self.adc_clip_rms) or self.adc_clip_rms<=0:raise ValueError('positive ADC range required')


def encode(x,bits):
    if bits==0:return x
    maximum=x.abs().amax(dim=-1,keepdim=True)
    levels=2**(bits-1)-1
    return maximum*torch.round(x/maximum.clamp_min(1e-30)*levels)/levels


@torch.no_grad()
def factory_calibration(C,encoder_gain,X,target,settings):
    settings.validate()
    c=torch.as_tensor(C,dtype=torch.complex128,device='cpu')
    gain=torch.as_tensor(encoder_gain,dtype=torch.complex128,device='cpu')
    x=torch.as_tensor(X,dtype=torch.float64,device='cpu');t=torch.as_tensor(target,dtype=torch.float64,device='cpu')
    if c.ndim!=2 or x.ndim!=2 or x.shape[1]!=c.shape[1] or gain.shape!=(c.shape[1],) or t.shape!=(len(x),c.shape[0]):
        raise ValueError('incompatible calibration shapes')
    z=encode(x,settings.input_bits)*gain;mode=z@c.T;y=mode.real
    denominator=torch.sum(y*y)
    if denominator<=0 or not torch.isfinite(mode).all():raise ValueError('nonzero finite calibration modes required')
    scale=float(torch.sum(y*t)/denominator)
    rms=float(torch.mean(y*y).sqrt());power=float(torch.mean(mode.abs()**2))
    return dict(gain=scale,adc_limit=settings.adc_clip_rms*rms,
                photon_alpha=math.sqrt(settings.photons/power) if settings.photons else None,
                mode_power=power,eta_mode=float(torch.sum(mode.abs()**2)/torch.sum(z.abs()**2)),
                vectors=len(x),settings=asdict(settings))


class FrozenOpticalBlock(nn.Module):
    def __init__(self,C,encoder_gain,calibration,settings,seed=0):
        super().__init__();settings.validate();self.settings=settings;self.calibration=dict(calibration)
        self.register_buffer('C',torch.as_tensor(C,dtype=torch.complex64).clone())
        self.register_buffer('encoder_gain',torch.as_tensor(encoder_gain,dtype=torch.complex64).clone())
        if self.C.ndim!=2 or self.encoder_gain.shape!=(self.C.shape[1],):raise ValueError('incompatible block shapes')
        self.seed=int(seed);self._generator=None;self._generator_device=None

    def reset_rng(self,seed=None):
        if seed is not None:self.seed=int(seed)
        self._generator=torch.Generator(device=self.C.device).manual_seed(self.seed)
        self._generator_device=self.C.device

    def forward(self,x):
        if x.shape[-1]!=self.C.shape[1]:raise ValueError('wrong input width')
        if self._generator is None or self._generator_device!=self.C.device:self.reset_rng()
        z=encode(x.float(),self.settings.input_bits)*self.encoder_gain
        mode=z@self.C.T;s=self.settings
        if s.reference_jitter_rad:
            theta=torch.randn((*x.shape[:-1],1),device=mode.device,generator=self._generator)*s.reference_jitter_rad
            y=(mode*torch.exp(-1j*theta)).real
        else:y=mode.real
        if s.photons:
            # Alpha is frozen from factory calibration. No runtime input rescales noise.
            nominal=self.calibration['settings']['photons']
            if not nominal or not self.calibration['photon_alpha']:raise ValueError('photon calibration required')
            alpha=self.calibration['photon_alpha']*math.sqrt(s.photons/nominal)
            y=y+torch.randn(y.shape,device=y.device,generator=self._generator)*math.sqrt(.25+s.read_noise**2)/alpha
        if s.adc_bits:
            limit=self.calibration['adc_limit'];step=2*limit/(2**s.adc_bits)
            code=torch.floor((y+limit)/step).clamp(0,2**s.adc_bits-1)
            y=-limit+(code+.5)*step
        return (y*self.calibration['gain']).to(x.dtype)


class HybridTileLinear(nn.Module):
    """One optical tile plus the remaining dense weights, with no double count."""
    def __init__(self,weight,block,bias=None,row=0,col=0):
        super().__init__();weight=torch.as_tensor(weight).detach().float().clone()
        m,n=block.C.shape
        if row<0 or col<0 or row+m>weight.shape[0] or col+n>weight.shape[1]:raise ValueError('tile outside matrix')
        weight[row:row+m,col:col+n]=0
        self.register_buffer('digital_weight',weight)
        self.register_buffer('bias',None if bias is None else bias.detach().float().clone())
        self.block=block;self.row=row;self.col=col

    def forward(self,x):
        y=F.linear(x.float(),self.digital_weight,self.bias)
        m,n=self.block.C.shape
        y[...,self.row:self.row+m]+=self.block(x[...,self.col:self.col+n]).float()
        return y.to(x.dtype)
