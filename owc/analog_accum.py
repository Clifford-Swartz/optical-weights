"""Explicit analog accumulation hypothesis: noisy tile reads, then one ADC.

Per-route calibrated gain is assumed realizable before integration. Readout
noise is generated independently on every tile; integrator noise and finite
charge range apply at every addition. No global fitted correction follows the
sum. Fast gain switching and analog component performance are unmeasured.
"""
from dataclasses import replace
import math
import torch
from torch import nn
from .candidate import FrozenOpticalBlock
from .projection import TileProjection


@torch.no_grad()
def integration_limits(blocks,boxes,calibration,clip_rms=8.):
    groups={}
    for block,(r,c,m,n) in zip(blocks,boxes):
        if block.settings.adc_bits:raise ValueError('partial readouts must be unquantized')
        quiet=replace(block.settings,photons=0,reference_jitter_rad=0,adc_bits=0)
        device=FrozenOpticalBlock(block.C,block.encoder_gain,block.calibration,quiet)
        value=device(calibration[...,c:c+n]).float()
        groups[r]=groups.get(r,torch.zeros_like(value))+value
    return {r:float(value.square().mean().sqrt())*clip_rms for r,value in groups.items()}


class AnalogTileProjection(nn.Module):
    def __init__(self,blocks,boxes,n_in,n_out,limits,adc_bits=8,noise_rms_fraction=0.,clip_rms=8.,seed=0):
        super().__init__();coverage=TileProjection(blocks,boxes,n_in,n_out)
        if any(b.settings.adc_bits for b in blocks):raise ValueError('ADC belongs after integration, not on each tile')
        if any(not math.isfinite(v) or v<=0 for v in limits.values()):raise ValueError('positive integrator limits required')
        if noise_rms_fraction<0 or not math.isfinite(noise_rms_fraction):raise ValueError('invalid integrator noise')
        self.blocks=coverage.blocks;self.boxes=list(boxes);self.n_in=n_in;self.n_out=n_out;self.limits=dict(limits)
        self.adc_bits=adc_bits;self.noise_fraction=noise_rms_fraction;self.clip_rms=clip_rms;self.seed=seed
        self.generator=None;self.last_saturation_fraction=0.

    def reset_rng(self,seed=None):
        if seed is not None:self.seed=seed
        self.generator=None

    def forward(self,x):
        if self.generator is None or self.generator.device!=x.device:self.generator=torch.Generator(device=x.device).manual_seed(self.seed)
        output=torch.zeros((*x.shape[:-1],self.n_out),device=x.device,dtype=torch.float32)
        saturated=torch.zeros((),device=x.device);samples=0
        for r in sorted(self.limits):
            indices=[i for i,box in enumerate(self.boxes) if box[0]==r]
            m=self.boxes[indices[0]][2];acc=torch.zeros((*x.shape[:-1],m),device=x.device)
            limit=self.limits[r]
            for i in indices:
                _,c,_,n=self.boxes[i];acc=acc+self.blocks[i](x[...,c:c+n]).float()
                if self.noise_fraction:
                    acc=acc+torch.randn(acc.shape,device=x.device,generator=self.generator)*(self.noise_fraction*limit/self.clip_rms)
                saturated+=(acc.abs()>limit).sum();samples+=acc.numel();acc=acc.clamp(-limit,limit)
            if self.adc_bits:
                step=2*limit/2**self.adc_bits;code=torch.floor((acc+limit)/step).clamp(0,2**self.adc_bits-1)
                acc=-limit+(code+.5)*step
            output[...,r:r+m]=acc
        self.last_saturation_fraction=float(saturated/samples)
        return output.to(x.dtype)
