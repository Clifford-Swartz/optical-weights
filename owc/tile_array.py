"""Small joint-propagation controls built from the original reference solver.

Opaque gaps separate existing local mask regions. Local edge-cell models are
retained. All regions share each free-space propagation plane; there are no
inter-plane baffles or artificial clipping to an individual tile's window.
"""
from dataclasses import replace
import math
import torch
from torch.nn import functional as F
from .system import OpticalSystem,Plate,PreparedStack


class JointTileArray:
    def __init__(self,cfg,phases,draws=None,gap_pixels=64,N=64,M=64,device='cpu'):
        self.cfg=cfg;self.count=len(phases);self.N=N;self.M=M;self.side=math.isqrt(self.count)
        if self.side**2!=self.count or gap_pixels<0:raise ValueError('square array and nonnegative gap required')
        self.P=cfg.P*self.side+gap_pixels*(self.side-1);self.os=cfg.oversample;self.Ps=cfg.plate_samples
        unit=self.P*cfg.pitch**2/cfg.wavelength
        global_cfg=replace(cfg,P=self.P,d_rel=[d/unit for d in cfg.gaps()],d0_rel=None,dK_rel=None)
        self.global_system=OpticalSystem(global_cfg,N=N,M=M,device=device)
        self.local=OpticalSystem(cfg,N=N,M=M,device=device);self.transmissions=[]
        for i,phase in enumerate(phases):
            with torch.no_grad():self.local.stack.phases.copy_(torch.as_tensor(phase,device=device))
            prep=self.local.stack.prepare(None if draws is None else draws[i])
            if any(p.t.shape!=(self.Ps,self.Ps) for p in prep.plates):raise ValueError('this joint control uses unshifted local regions')
            if prep.gaps!=cfg.gaps() or prep.wavelength!=cfg.wavelength:raise ValueError('all local regions must share the design gaps and wavelength')
            self.transmissions.append([p.t.detach().clone() for p in prep.plates])
        self.positions=[((i//self.side)*(cfg.P+gap_pixels)*self.os,(i%self.side)*(cfg.P+gap_pixels)*self.os) for i in range(self.count)]
        off=global_cfg.plate_offset;ps=global_cfg.plate_samples;self.box=(off,off+ps,off,off+ps)
        self.gaps=cfg.gaps();self.device=torch.device(device)

    def prepare(self,present=None):
        present=list(range(self.count)) if present is None else list(present);plates=[]
        size=self.P*self.os
        for k in range(self.cfg.K):
            t=torch.zeros(size,size,dtype=self.local.stack.cdtype,device=self.device)
            for i in present:
                r,c=self.positions[i];t[r:r+self.Ps,c:c+self.Ps]=self.transmissions[i][k]
            plates.append(Plate(t,*self.box))
        return PreparedStack(plates,self.gaps,self.cfg.wavelength)

    @torch.no_grad()
    def matrix(self,present=None,input_tiles=None,chunk=8):
        """Complex joint transfer, in tile-major local mode order."""
        inputs=list(range(self.count)) if input_tiles is None else list(input_tiles)
        prep=self.prepare(present);C=torch.zeros(self.count*self.M,self.count*self.N,dtype=self.local.stack.cdtype,device=self.device)
        size=self.P*self.os;lo=self.cfg.plate_offset;hi=self.cfg.n-lo-self.Ps
        for source in inputs:
            r,c=self.positions[source]
            for begin in range(0,self.N,chunk):
                end=min(self.N,begin+chunk);x=torch.zeros(end-begin,self.N,device=self.device)
                x[torch.arange(end-begin,device=self.device),torch.arange(begin,end,device=self.device)]=1
                field,_=self.local.encoder.forward_box(x);u=torch.zeros(end-begin,size,size,dtype=field.dtype,device=self.device)
                u[:,r:r+self.Ps,c:c+self.Ps]=field
                output=self.global_system.stack.apply(u,prep,self.box)
                for dest,(rr,cc) in enumerate(self.positions):
                    patch=output[:,self.box[0]+rr:self.box[0]+rr+self.Ps,self.box[2]+cc:self.box[2]+cc+self.Ps]
                    local_field=F.pad(patch,(lo,hi,lo,hi))
                    y=self.local.detector(local_field,return_complex=True)
                    C[dest*self.M:(dest+1)*self.M,source*self.N+begin:source*self.N+end]=y.T
        return C
