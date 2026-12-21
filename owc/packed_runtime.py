"""P2 shared-carrier, shared-receiver runtime with two-sided route transients.

Global carrier and common ADC calibration are frozen from training. All optical
regions are read separately before electronic summation. The input and output
selectors are passive complex-field vectors; coarse stray light is concentrated
into one other module. Their first-order responses and the encoder response are
integrated analytically over the homodyne exposure. Factory-aligned carrier
phases are retained on unwanted modules. No model weights exist in this runtime.

Each projection/vector job commands zero code and parks at its first route for
32 time constants before starting. Finite zero-code leakage is retained; the
unknown preceding state's exponentially small tail is bounded, not fitted.
"""
from dataclasses import asdict
import math
import numpy as np
import torch
from torch import nn
from owc.source_routing import SourceState,encoded_field,route_vector,exposure_weight


def bank_gain(encoder,state,seed=450000):
    rng=np.random.default_rng(seed);actual=np.asarray(encoder,dtype=complex)*(1+state.amplitude_sigma*rng.normal(size=len(encoder)))
    actual*=np.linalg.norm(encoder)/np.linalg.norm(actual)
    actual*=np.exp(1j*state.channel_phase_sigma*rng.normal(size=len(encoder)))
    return actual


def torch_field(x,gain,state):
    """Same bounded signed field law as frozen R1, including finite zero bias."""
    if x.shape[-1]!=len(gain):raise ValueError('wrong source-bank width')
    scale=x.abs().amax(-1,keepdim=True);u=x/scale.clamp_min(1e-30);levels=2**(state.bits-1)-1
    if state.quantization=='field':q=torch.round(u*levels)/levels
    else:q=u.sign()*torch.sqrt(torch.round(u*u*levels)/levels)
    desired=q.sign()*q.abs().pow(state.gamma)
    amp=torch.sin(torch.asin(desired.clamp(-1,1))+state.bias_rad)
    phase=state.chirp_rad*q+state.sign_phase_rad*(q<0)
    field=torch.complex(amp*torch.cos(phase),amp*torch.sin(phase))*gain
    if state.architecture!='fixed':raise ValueError('P2 primary uses fixed carrier only')
    return field,scale


def hierarchical_route(tile,module_count,carrier_phases,output=False,total_loss_db=1.,local_leak=.001,coarse_leak=.001,seed=640000,ports=16):
    """Two disjoint module supports, with unit total power before insertion loss."""
    mid,port=tile['module'],tile['port'];i=tile['id'];other=(mid-1)%module_count
    if module_count<2 and coarse_leak:raise ValueError('coarse leakage needs a second module')
    phase=carrier_phases[mid] if output else 0.
    rng=np.random.default_rng(seed+i+(100000 if output else 0))
    local=route_vector(port,ports,0,local_leak,seed+i*100+(200000 if output else 0))
    stray=route_vector(port,ports,0,local_leak,seed+i*100+300000+(200000 if output else 0))
    amplitude=10**(-(total_loss_db/2)/20)
    result={mid:amplitude*math.sqrt(1-coarse_leak)*np.exp(1j*phase)*local}
    if coarse_leak:result[other]=amplitude*math.sqrt(coarse_leak)*np.exp(1j*(phase+rng.uniform(-np.pi,np.pi)))*stray
    assert np.isclose(sum(np.vdot(v,v).real for v in result.values()),10**(-(total_loss_db/2)/10))
    return result


def collected_transfer(matrices,carrier_phases,b,a,modes=64):
    value=np.zeros((modes,modes),dtype=np.complex128)
    for mid in b.keys() & a.keys():
        C=matrices[mid];ports=len(a[mid]);blocks=C.reshape(ports,modes,ports,modes)
        value+=np.exp(1j*carrier_phases[mid])*np.einsum('d,dosi,s->oi',b[mid].conj(),blocks,a[mid],optimize=True)
    return value


def exposure_transfers(matrices,phases,current,previous,start=6.,width=1.,tau_encoder=1.,tau_input=1.,tau_output=1.,route_kwargs=None,modes=64):
    """Fold the eight transient terms into current-field and old-field matrices."""
    kwargs={} if route_kwargs is None else route_kwargs;count=len(matrices)
    an=hierarchical_route(current,count,phases,False,**kwargs);bn=hierarchical_route(current,count,phases,True,**kwargs)
    if previous['id']==current['id']:ao,bo=an,bn
    else:ao=hierarchical_route(previous,count,phases,False,**kwargs);bo=hierarchical_route(previous,count,phases,True,**kwargs)
    Hnn=collected_transfer(matrices,phases,bn,an,modes)
    if previous['id']==current['id']:Hno=Hon=Hoo=Hnn
    else:
        Hno=collected_transfer(matrices,phases,bn,ao,modes);Hon=collected_transfer(matrices,phases,bo,an,modes);Hoo=collected_transfer(matrices,phases,bo,ao,modes)
    terms=[Hnn,Hno-Hnn,Hon-Hnn,Hoo-Hno-Hon+Hnn]
    rates=[0.,1/tau_input,1/tau_output,1/tau_input+1/tau_output]
    steady=sum(exposure_weight(rate,start,width)*term for rate,term in zip(rates,terms))
    old=sum(exposure_weight(rate+1/tau_encoder,start,width)*term for rate,term in zip(rates,terms))
    return steady-old,old,Hnn


def make_factory(manifest,matrices,weights,calibration_inputs,encoder,photons=1000.,clip_rms=16.):
    records={};powers=[];realpowers=[];construction={}
    for tile in sorted(manifest,key=lambda t:t['id']):
        i,m,p,r,c=tile['id'],tile['module'],tile['port'],tile['row'],tile['col'];name=tile['name']
        C=np.asarray(matrices[m][p*64:(p+1)*64,p*64:(p+1)*64],dtype=complex)
        x=calibration_inputs[name][:,c:c+64];target=x@weights[name][r:r+64,c:c+64].T
        z,s=encoded_field(x,encoder);mode=z@C.T;physical=mode.real*s
        gain=float(np.sum(physical*target)/np.sum(physical**2));power=float(np.mean(abs(mode)**2));rpower=float(np.mean(mode.real**2))
        powers.append(power);realpowers.append(rpower)
        pure=x@C.real.T;pure_gain=float(np.sum(pure*target)/np.sum(pure**2))
        construction[i]=pure_gain
        records[i]=dict(tile_id=i,gain=gain,mode_power=power,real_power=rpower,route_adc_limit=clip_rms*math.sqrt(rpower))
    alpha=math.sqrt(photons/np.mean(powers));limit=clip_rms*math.sqrt(float(np.mean(realpowers)))
    return dict(alpha=alpha,adc_limit=limit,adc_bits=10,records=records,construction_gains=construction,
        pooled_calibration_photons=photons,calibration_vectors=next(iter(calibration_inputs.values())).shape[0],
        route_calibration_photons=[alpha*alpha*p for p in powers],
        carrier_photons_per_exposure=alpha*alpha*float(np.vdot(encoder,encoder).real),
        shared_physical_encoder_modes=64,shared_physical_receiver_modes=64,common_adc_range=True)


def prepare_projection(name,manifest,matrices,phases,shape,case='modest_timed',profile=None):
    tiles=sorted([t for t in manifest if t['name']==name],key=lambda t:(t['row'],t['col']))
    A=np.zeros((shape[0]//64,shape[1]//64,64,64),dtype=np.complex64);B=np.zeros_like(A)
    kwargs=dict(total_loss_db=0.,local_leak=0.,coarse_leak=0.) if case=='ideal_steady' else dict(total_loss_db=1.,local_leak=.001,coarse_leak=.001)
    for j,tile in enumerate(tiles):
        previous=tiles[j-1] if j else tile
        if case=='ideal_steady':
            p=tile['port'];a=np.asarray(matrices[tile['module']][p*64:(p+1)*64,p*64:(p+1)*64]);b=np.zeros_like(a)
        else:
            a,b,steady=exposure_transfers(matrices,phases,tile,previous,route_kwargs=kwargs)
            if case=='modest_steady':a,b=steady,np.zeros_like(steady)
            elif case!='modest_timed':raise ValueError('unknown packed case')
        A[tile['row']//64,tile['col']//64]=a;B[tile['row']//64,tile['col']//64]=b
    return A,B,tiles


class PackedProjection(nn.Module):
    """Vectorized emulation of a serial shared-bank projection schedule."""
    def __init__(self,A,B,tiles,n_in,n_out,encoder,factory,case='modest_timed',power_multiplier=1.,adc_bits=10,route_adc=False,seed=730000,precision=torch.float32):
        super().__init__();self.n_in=n_in;self.n_out=n_out;self.rows=n_out//64;self.cols=n_in//64
        if A.shape!=(self.rows,self.cols,64,64) or B.shape!=A.shape:raise ValueError('incompatible transfer grid')
        if len(tiles)!=self.rows*self.cols or sorted((t['row']//64,t['col']//64) for t in tiles)!=[(r,c) for r in range(self.rows) for c in range(self.cols)]:raise ValueError('projection tiles must cover weights exactly once')
        self.case=case;self.adc_bits=adc_bits;self.seed=seed;self.generator=None;self.generator_device=None;self.precision=precision
        self.source=SourceState() if case=='ideal_steady' else SourceState(amplitude_sigma=.0025,channel_phase_sigma=.005,bias_rad=.002,chirp_rad=.025)
        cdtype=torch.complex128 if precision==torch.float64 else torch.complex64
        self.register_buffer('gain_bank',torch.as_tensor(bank_gain(encoder,self.source),dtype=cdtype))
        self.register_buffer('A',torch.as_tensor(A,dtype=cdtype).permute(1,3,0,2).contiguous().reshape(self.cols,64,self.n_out))
        self.register_buffer('B',torch.as_tensor(B,dtype=cdtype).permute(1,3,0,2).contiguous().reshape(self.cols,64,self.n_out))
        self.has_previous=bool(np.any(B))
        gains=np.zeros((self.rows,self.cols));limits=np.zeros_like(gains)
        for t in tiles:
            record=factory['records'][t['id']] if t['id'] in factory['records'] else factory['records'][str(t['id'])]
            gains[t['row']//64,t['col']//64]=record['gain'];limits[t['row']//64,t['col']//64]=record['route_adc_limit']
        if case!='ideal_steady':gains*=10**(1/20)
        self.register_buffer('gains',torch.as_tensor(gains,dtype=precision))
        self.register_buffer('limits',torch.as_tensor(limits if route_adc else np.full_like(limits,factory['adc_limit']),dtype=precision))
        self.alpha=float(factory['alpha'])*math.sqrt(power_multiplier);self.phase=0. if case=='ideal_steady' else .025
        self.jitter=.02 if case=='ideal_steady' else math.hypot(.02,.01)
        self.noise_enabled=True;self.collect_stats=False;self.last_stats={}

    def reset_rng(self,seed=None):
        if seed is not None:self.seed=int(seed)
        self.generator=torch.Generator(device=self.A.device).manual_seed(self.seed);self.generator_device=self.A.device

    def forward(self,x):
        if x.shape[-1]!=self.n_in:raise ValueError('wrong input width')
        if self.generator is None or self.generator_device!=self.A.device:self.reset_rng()
        leading=x.shape[:-1];flat=x.reshape(-1,self.cols,64).to(self.precision)
        z,scale=torch_field(flat,self.gain_bank,self.source)
        modes=torch.bmm(z.transpose(0,1),self.A)
        if self.has_previous:
            previous=z.roll(1,dims=1)
            modes=modes+torch.bmm(previous.transpose(0,1),self.B)
            # First tile starts from the known guarded zero-code field, not the last input chunk.
            zero=torch.sin(flat.new_tensor(self.source.bias_rad))*self.gain_bank
            correction=(zero-z[:,-1,:])@self.B[0,:,:64]
            modes[0,:,:64]+=correction
        mode=modes.reshape(self.cols,len(flat),self.rows,64).permute(1,2,0,3)
        # No source power or gain is adjusted using the runtime vector.
        if self.noise_enabled:
            phase=self.phase-torch.randn((*mode.shape[:-1],1),device=mode.device,dtype=self.precision,generator=self.generator)*self.jitter
            value=(mode*torch.exp(1j*phase)).real
            value=value+torch.randn(value.shape,device=value.device,dtype=self.precision,generator=self.generator)*math.sqrt(.25+.25**2)/self.alpha
        else:value=(mode*np.exp(1j*self.phase)).real
        if self.collect_stats:
            limit=self.limits[None,:,:,None];clipped=(value<-limit)|(value>=limit)
            power=(mode.abs()**2).mean(dim=(0,3)).detach().cpu().numpy()*self.alpha**2
            self.last_stats=dict(clipped_fraction=float(clipped.to(self.precision).mean().cpu()),
                clipped_energy_fraction=float((value.square()*clipped).sum().cpu()/value.square().sum().clamp_min(1e-30).cpu()),
                useful_temporal_mode_photons_mean=float(np.mean(power)),useful_temporal_mode_photons_min_route=float(np.min(power)),
                useful_temporal_mode_photons_max_route=float(np.max(power)),useful_temporal_mode_photons_by_route=power.tolist())
        if self.adc_bits:
            limit=self.limits[None,:,:,None];step=2*limit/2**self.adc_bits
            code=torch.floor((value+limit)/step).clamp(0,2**self.adc_bits-1);value=-limit+(code+.5)*step
        value=value*scale[:,None,:,0,None]*self.gains[None,:,:,None]
        return value.sum(2).reshape(*leading,self.n_out).to(x.dtype)
