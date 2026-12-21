"""Batched training of equal-geometry glass tiles; final scoring uses OpticalSystem.

Uses the same angular-spectrum, aperture, mode normalization and etch-depth
conventions. Narrow-edge quadrature accelerates training only. Independent
device errors can be supplied explicitly for reference-solver cross-checks.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .system import OpticalSystem,wrap_quantized
from .edge_fast import narrow_edges


class BatchGlass(nn.Module):
    def __init__(self,cfg,count,N=64,M=64,device='cuda',seed=0):
        super().__init__();self.cfg=cfg;self.count=count;self.N=N;self.M=M;self.beta=1.
        self.reference=OpticalSystem(cfg,N=N,M=M,device=device)
        self.reference.stack.phases.requires_grad_(False)
        g=torch.Generator(device=device).manual_seed(seed)
        self.phases=nn.Parameter(torch.rand(count,cfg.K,cfg.P,cfg.P,device=device,generator=g)*2*math.pi)
        self.register_buffer('freq',torch.fft.fftfreq(cfg.n,d=cfg.dx,device=device,dtype=torch.float64))
        pos=torch.arange(cfg.n,device=device,dtype=torch.float64)-(cfg.n/2-.5)
        self.register_buffer('xx',pos[None,:]);self.register_buffer('yy',pos[:,None])

    def H(self,d,wavelength):
        cfg=self.cfg;f=self.freq;fx=f[None,:];fy=f[:,None];f2=fx*fx+fy*fy;inv=1/wavelength
        kz=torch.sqrt((inv*inv-f2).clamp_min(0));base=-2*math.pi*f2/(kz+inv)
        dd=d.to(torch.float64)[:,None,None]
        ul=1/(wavelength*torch.sqrt((2*dd/(cfg.n*cfg.dx))**2+1))
        mask=(f2<inv*inv)[None]&((fx.abs()[None]<=ul)&(fy.abs()[None]<=ul))
        if not cfg.band_limit:mask=(f2<inv*inv)[None].expand(self.count,-1,-1).clone()
        if cfg.n%2==0:mask[:,cfg.n//2,:]=False;mask[:,:,cfg.n//2]=False
        phase=dd*base
        return torch.complex(torch.cos(phase)*mask,torch.sin(phase)*mask).to(torch.complex64)

    def forward(self,x,perturb=None):
        cfg=self.cfg;T,B,_=x.shape;dev=x.device
        p=perturb or {};wl=float(p.get('wavelength',cfg.wavelength))
        gaps=p.get('gap_scale',torch.ones(T,cfg.K+1,device=dev))
        u=self.reference.encoder(x.reshape(T*B,self.N)).reshape(T,B,cfg.n,cfg.n)
        for k in range(cfg.K+1):
            H=self.H(gaps[:,k]*cfg.gaps()[k],wl)
            u=torch.fft.ifft2(torch.fft.fft2(u,norm='ortho')*H[:,None],norm='ortho')
            if k==cfg.K:break
            phi=wrap_quantized(self.phases[:,k],cfg.levels,self.beta)
            if 'level_offsets' in p:
                levels=torch.round(self.phases[:,k].detach()/(2*math.pi/cfg.levels)).long()%cfg.levels
                phi=phi+p['level_offsets'][levels]
            if 'phase_noise' in p:phi=phi+p['phase_noise'][:,k]
            phi=phi*(cfg.wavelength/wl)
            sigma=p.get('edge_sigma',0.)
            t=narrow_edges(phi,sigma,cfg.oversample) if sigma else torch.exp(1j*phi).repeat_interleave(cfg.oversample,-2).repeat_interleave(cfg.oversample,-1)
            if 'shifts' in p or 'rotations' in p:
                shift=p.get('shifts',torch.zeros(T,cfg.K,2,device=dev))[:,k].to(torch.float64)*cfg.oversample
                angle=p.get('rotations',torch.zeros(T,cfg.K,device=dev))[:,k].to(torch.float64)
                xo=self.xx[None]-shift[:,1,None,None];yo=self.yy[None]-shift[:,0,None,None]
                cs=torch.cos(angle)[:,None,None];sn=torch.sin(angle)[:,None,None]
                xp=cs*xo+sn*yo;yp=-sn*xo+cs*yo
                grid=torch.stack([2*xp/(cfg.P*cfg.oversample),2*yp/(cfg.P*cfg.oversample)],dim=-1).float()
                channels=torch.stack([t.real,t.imag],dim=1)
                moved=F.grid_sample(channels,grid,mode='bilinear',padding_mode='zeros',align_corners=False)
                t=torch.complex(moved[:,0],moved[:,1])
            else:
                off=cfg.plate_offset;t=F.pad(t,(off,cfg.n-off-cfg.plate_samples,off,cfg.n-off-cfg.plate_samples))
            u=u*t[:,None]
        return self.reference.detector(u.reshape(T*B,cfg.n,cfg.n),return_complex=True).reshape(T,B,self.M)

    def training_draw(self,noise,generator):
        cfg=self.cfg;T=self.count;dev=self.phases.device
        rand=lambda shape:torch.rand(shape,device=dev,generator=generator)*2-1
        return dict(phase_noise=torch.randn(self.phases.shape,device=dev,generator=generator)*noise.etch_sigma,
                    level_offsets=rand((cfg.levels,))*noise.level_offset,
                    shifts=rand((T,cfg.K,2))*noise.shift_px,
                    rotations=rand((T,cfg.K))*noise.rotation_mrad*1e-3,
                    gap_scale=1+rand((T,cfg.K+1))*noise.gap_rel,
                    wavelength=cfg.wavelength+float(rand((1,))[0])*noise.wavelength_drift,
                    edge_sigma=noise.edge_rounding)
