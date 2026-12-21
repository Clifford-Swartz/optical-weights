"""Joint scalar propagation through rigid, shared phase-plate mosaics.

Each plate's entire transmission/aperture is moved about the module center.
Fields propagate on common planes; no individual tile window clips them after
propagation. Local quantization and rounded-edge cells use the original solver.
The global carrier is omitted by that solver; the reference is assumed aligned
at factory calibration. Separate reference-path drift can be applied to C.
"""
from dataclasses import replace
import math
import numpy as np
import torch
from owc.system import OpticalSystem,PlateStack,Plate,PreparedStack


def internal_plate_drift(base,delta_yx,delta_angles,delta_z,gaps):
    """Move internal plates while keeping input and detector end planes fixed.

    delta_z contains K longitudinal plate-position changes in metres. The K+1
    gap changes telescope to zero, so no common carrier phase is fabricated.
    """
    z=torch.as_tensor(delta_z,dtype=torch.float64)
    if z.ndim!=1 or len(z)+1!=len(gaps):raise ValueError('one z displacement per internal plate required')
    changes=torch.diff(torch.cat([z.new_zeros(1),z,z.new_zeros(1)]))
    nominal=torch.as_tensor(gaps,dtype=torch.float64)
    scales=torch.ones_like(nominal) if base.gap_scale is None else torch.as_tensor(base.gap_scale,dtype=torch.float64)
    moved=nominal*scales+changes
    if not torch.all(moved>0):raise ValueError('drift closes or reverses a propagation gap')
    shifts=torch.zeros(len(z),2,dtype=torch.float64) if base.shifts is None else torch.as_tensor(base.shifts,dtype=torch.float64)
    angles=torch.zeros(len(z),dtype=torch.float64) if base.rotations is None else torch.as_tensor(base.rotations,dtype=torch.float64)
    return replace(base,shifts=shifts+torch.as_tensor(delta_yx,dtype=torch.float64),rotations=angles+torch.as_tensor(delta_angles,dtype=torch.float64),gap_scale=moved/nominal)


def reference_path_phase(delta_path_m,wavelength):
    """A longer reference arm rotates detected signal by exp(-i k delta_L)."""
    return np.exp(-2j*np.pi*float(delta_path_m)/float(wavelength))


class SharedPlateModule:
    def __init__(self,cfg,phases,local_draws=None,sheet_draw=None,gap_pixels=64,N=64,M=64,device='cpu',clear_gaps=False):
        self.cfg=cfg;self.count=len(phases);self.side=math.isqrt(self.count);self.N=N;self.M=M;self.os=cfg.oversample
        if self.side**2!=self.count or gap_pixels<0 or cfg.encoding!='signed':raise ValueError('square signed-field module and nonnegative spacing required')
        self.P=cfg.P*self.side+gap_pixels*(self.side-1);self.Ps=cfg.plate_samples;self.device=torch.device(device)
        unit=self.P*cfg.pitch**2/cfg.wavelength
        self.global_cfg=replace(cfg,P=self.P,d_rel=[d/unit for d in cfg.gaps()],d0_rel=None,dK_rel=None)
        self.stack=PlateStack(self.global_cfg,device=device);self.stack.phases.requires_grad_(False)
        self.local=OpticalSystem(cfg,N=N,M=M,device=device);self.local.stack.phases.requires_grad_(False)
        self.sheet_draw=sheet_draw;self.clear_gaps=clear_gaps;self.transmissions=[]
        self.wavelength=cfg.wavelength if sheet_draw is None or sheet_draw.wavelength is None else float(sheet_draw.wavelength)
        for i,phase in enumerate(phases):
            with torch.no_grad():self.local.stack.phases.copy_(torch.as_tensor(phase,dtype=self.local.stack.phases.dtype,device=device))
            draw=None if local_draws is None else local_draws[i]
            if draw is not None:
                draw=replace(draw,shifts=None,rotations=None,gap_scale=None,wavelength=self.wavelength,
                             level_offsets=draw.level_offsets if sheet_draw is None else sheet_draw.level_offsets)
            elif sheet_draw is not None:
                draw=replace(sheet_draw,shifts=None,rotations=None,gap_scale=None,phase_noise=None)
            prepared=self.local.stack.prepare(draw)
            self.transmissions.append([p.t.detach().clone() for p in prepared.plates])
        self.positions=[((i//self.side)*(cfg.P+gap_pixels)*self.os,(i%self.side)*(cfg.P+gap_pixels)*self.os) for i in range(self.count)]
        off=self.global_cfg.plate_offset;ps=self.global_cfg.plate_samples;self.box=(off,off+ps,off,off+ps)
        index=self.local.detector.region_index.reshape(M,-1);n=cfg.n;local_off=cfg.plate_offset
        self.read_indices=[]
        for r,c in self.positions:
            y=index//n-local_off+off+r;x=index%n-local_off+off+c
            self.read_indices.append((y*self.global_cfg.n+x).reshape(-1))
        self.all_read_indices=torch.cat(self.read_indices);self.weight=self.local.detector.region_weight

    def prepare(self,present=None,geometry=None):
        if present is None:present=list(range(self.count))
        geometry=self.sheet_draw if geometry is None else geometry
        shifts=[(0.,0.)]*self.cfg.K;angles=[0.]*self.cfg.K;gaps=list(self.cfg.gaps())
        if geometry is not None:
            if geometry.wavelength is not None and float(geometry.wavelength)!=self.wavelength:raise ValueError('geometry changes cannot silently change fabricated wavelength scaling')
            if geometry.shifts is not None:shifts=torch.as_tensor(geometry.shifts).tolist()
            if geometry.rotations is not None:angles=torch.as_tensor(geometry.rotations).tolist()
            if geometry.gap_scale is not None:
                if len(geometry.gap_scale)!=self.cfg.K+1:raise ValueError('one scale per propagation gap required')
                gaps=[g*float(s) for g,s in zip(gaps,geometry.gap_scale)]
        if len(shifts)!=self.cfg.K or len(angles)!=self.cfg.K or any(g<=0 for g in gaps):raise ValueError('invalid sheet geometry')
        size=self.P*self.os;plates=[]
        if self.clear_gaps and len(present)!=self.count:raise ValueError('single-region controls require opaque gaps')
        for k in range(self.cfg.K):
            t=torch.full((size,size),1. if self.clear_gaps else 0.,dtype=self.local.stack.cdtype,device=self.device)
            for i in present:
                r,c=self.positions[i];t[r:r+self.Ps,c:c+self.Ps]=self.transmissions[i][k]
            if any(float(v)!=0 for v in shifts[k]) or angles[k]!=0:
                plates.append(self.stack._move(t,shifts[k],angles[k]))
            else:plates.append(Plate(t,*self.box))
        return PreparedStack(plates,gaps,self.wavelength)

    def read(self,output,destinations=None):
        if destinations is None:index=self.all_read_indices;count=self.count
        else:index=torch.cat([self.read_indices[i] for i in destinations]);count=len(destinations)
        selected=output.reshape(*output.shape[:-2],-1).index_select(-1,index)
        selected=selected.reshape(*output.shape[:-2],count,self.M,-1)
        return (selected*self.weight).sum(-1).reshape(*output.shape[:-2],count*self.M)

    @torch.no_grad()
    def matrix(self,geometry=None,present=None,input_tiles=None,chunk=1,progress=None,prepared=None):
        if chunk<1:raise ValueError('positive probe chunk required')
        inputs=list(range(self.count)) if input_tiles is None else list(input_tiles)
        if prepared is None:prepared=self.prepare(present,geometry)
        C=torch.zeros(self.count*self.M,self.count*self.N,dtype=self.local.stack.cdtype,device=self.device)
        size=self.P*self.os
        for source in inputs:
            r,c=self.positions[source]
            for begin in range(0,self.N,chunk):
                end=min(self.N,begin+chunk);x=torch.zeros(end-begin,self.N,device=self.device)
                x[torch.arange(end-begin,device=self.device),torch.arange(begin,end,device=self.device)]=1
                field,_=self.local.encoder.forward_box(x);u=torch.zeros(end-begin,size,size,dtype=field.dtype,device=self.device)
                u[:,r:r+self.Ps,c:c+self.Ps]=field
                output=self.stack.apply(u,prepared,self.box)
                C[:,source*self.N+begin:source*self.N+end]=self.read(output).T
            if progress:progress(source,len(inputs))
        return C
