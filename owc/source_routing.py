"""R1 fixed-carrier source and passive routing sensitivity model.

The glass operator is frozen. A shared 64-mode carrier encodes x/absmax(x);
electronics restore absmax AFTER homodyne detection/ADC. No vector-dependent
optical power is silently supplied. The comparison 'scaled' source explicitly
requires vector-dependent optical field scaling, at equal mean carrier budget.

The bounded sine transfer is a generic interferometric surrogate, not a fitted
commercial device. Gamma, bias, code phase and sign phase are residual LUT errors.
Route coefficients conserve power. A first-order complex-field transition is a
declared phenomenological hypothesis, integrated over the entire exposure.
Strong-LO quadrature noise uses the existing .25 vacuum variance convention;
fixed electronic read variance is added once per integration. LO power, driver
watts and real time constants are not inferred from this model.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class SourceState:
    bits: int = 8
    architecture: str = 'fixed'
    quantization: str = 'field'
    gamma: float = 1.
    bias_rad: float = 0.
    chirp_rad: float = 0.
    sign_phase_rad: float = 0.
    amplitude_sigma: float = 0.
    channel_phase_sigma: float = 0.

    def validate(self):
        if self.bits not in range(2,17) or self.architecture not in ('fixed','scaled') or self.quantization not in ('field','power'):
            raise ValueError('invalid source coding')
        if not all(math.isfinite(v) for v in asdict(self).values() if isinstance(v,(int,float))):
            raise ValueError('finite source parameters required')
        if self.gamma<=0 or self.amplitude_sigma<0 or self.channel_phase_sigma<0:
            raise ValueError('invalid source error magnitude')


def encoded_field(x, encoder, state=SourceState(), scale_reference=1., seed=450000):
    state.validate();x=np.asarray(x,dtype=np.float64);encoder=np.asarray(encoder,dtype=np.complex128)
    if x.ndim!=2 or encoder.shape!=(x.shape[1],) or not np.isfinite(x).all() or scale_reference<=0:
        raise ValueError('incompatible or invalid source input')
    scale=np.max(np.abs(x),axis=1,keepdims=True)
    u=np.divide(x,scale,out=np.zeros_like(x),where=scale!=0);levels=2**(state.bits-1)-1
    if state.quantization=='field':q=np.round(u*levels)/levels
    else:q=np.sign(u)*np.sqrt(np.round(u*u*levels)/levels)
    desired=np.sign(q)*np.abs(q)**state.gamma
    amplitude=np.sin(np.arcsin(np.clip(desired,-1,1))+state.bias_rad)
    phase=state.chirp_rad*q+state.sign_phase_rad*(q<0)
    rng=np.random.default_rng(seed);amp=1+state.amplitude_sigma*rng.normal(size=len(encoder))
    # Redistribute the fixed carrier among channels, preserving its total power.
    actual=encoder*amp;actual*=np.linalg.norm(encoder)/np.linalg.norm(actual)
    actual*=np.exp(1j*state.channel_phase_sigma*rng.normal(size=len(encoder)))
    field=amplitude*np.exp(1j*phase)*actual
    if state.architecture=='fixed':restore=scale
    else:field=field*(scale/scale_reference);restore=np.full_like(scale,scale_reference)
    return field,restore


def route_vector(port, ports, loss_db=0., leakage_power=0., seed=460000):
    if not 0<=port<ports or not 0<=leakage_power<=1 or not math.isfinite(loss_db) or loss_db<0 or (ports==1 and leakage_power):
        raise ValueError('invalid passive route')
    rng=np.random.default_rng(seed+port)
    route=np.exp(1j*rng.uniform(-np.pi,np.pi,ports))*math.sqrt(leakage_power/max(1,ports-1))
    route[port]=math.sqrt(1-leakage_power)
    return route*10**(-loss_db/20)


def route_matrix(C, receiver, route, modes=64):
    C=np.asarray(C);route=np.asarray(route)
    if C.shape!=(len(route)*modes,len(route)*modes):raise ValueError('incompatible module matrix')
    blocks=C[receiver*modes:(receiver+1)*modes].reshape(modes,len(route),modes)
    return np.einsum('j,ojc->oc',route,blocks)


def exposure_weight(rate,start,width):
    if rate<0 or start<0 or width<=0 or not all(math.isfinite(v) for v in (rate,start,width)):
        raise ValueError('invalid exposure')
    return 1. if rate==0 else math.exp(-rate*start)*(-math.expm1(-rate*width))/(rate*width)


def integrated_transition(C,receiver,current,previous,new_route,old_route,start=0.,width=1.,tau_encoder=1.,tau_router=1.):
    """Exact exposure average for two first-order field responses, including cross term."""
    if tau_encoder<=0 or tau_router<=0:raise ValueError('positive time constants required')
    H=route_matrix(C,receiver,new_route,current.shape[1]);D=route_matrix(C,receiver,old_route-new_route,current.shape[1])
    dz=previous-current
    components=[current@H.T,dz@H.T,current@D.T,dz@D.T]
    rates=[0.,1/tau_encoder,1/tau_router,1/tau_encoder+1/tau_router]
    mean=sum(exposure_weight(k,start,width)*v for k,v in zip(rates,components))
    # Intensity must be integrated before averaging, not inferred from |mean field|^2.
    output_power=0.;input_power=0.
    zs=[current,dz,current,dz];rs=[new_route,new_route,old_route-new_route,old_route-new_route]
    for a in range(4):
        for b in range(4):
            weight=exposure_weight(rates[a]+rates[b],start,width)
            output_power+=weight*float(np.vdot(components[a],components[b]).real)/components[a].size
            input_power+=weight*float((np.vdot(zs[a],zs[b])*np.vdot(rs[a],rs[b])).real)/len(current)
    return mean,max(0.,output_power),max(0.,input_power)


def steady_modes(C,side,x,encoder,state=SourceState(),scale_reference=1.,loss_db=0.,leakage_power=0.,source_seed=450000,route_seed=460000):
    modes=[];restores=[];inputs=[]
    for i in range(side*side):
        col=i%side;z,restore=encoded_field(x[:,col*64:(col+1)*64],encoder,state,scale_reference,source_seed)
        route=route_vector(i,side*side,loss_db,leakage_power,route_seed)
        modes.append(z@route_matrix(C,i,route).T);restores.append(restore)
        inputs.append(float(np.mean(np.sum(np.abs(z)**2,axis=1))*np.vdot(route,route).real))
    return modes,restores,inputs


def make_calibration(C,side,W,cal,encoder,photons=1000.,clip_rms=16.,state=SourceState(),scale_reference=1.,carrier_alpha=None):
    modes,restore,_=steady_modes(C,side,cal,encoder,state,scale_reference)
    powers=[float(np.mean(np.abs(m)**2)) for m in modes]
    alpha=math.sqrt(photons/np.mean(powers)) if carrier_alpha is None else float(carrier_alpha);records=[]
    for i,m in enumerate(modes):
        row,col=i//side,i%side;target=cal[:,col*64:(col+1)*64]@W[row*64:(row+1)*64,col*64:(col+1)*64].T
        prediction=m.real*restore[i]
        records.append(dict(gain=float(np.sum(prediction*target)/np.sum(prediction**2)),
                            adc_limit=float(clip_rms*np.sqrt(np.mean(m.real**2))),calibration_mode_power=powers[i]))
    return dict(alpha=alpha,records=records,photons_pooled_mean=alpha*alpha*float(np.mean(powers)),
                route_detected_photons=[alpha*alpha*p for p in powers],state=asdict(state),scale_reference=scale_reference,
                calibration_vectors=len(cal),carrier_photons_per_exposure=alpha*alpha*float(np.vdot(encoder,encoder).real))


def read_modes(modes,restores,calibration,seed,loss_db=0.,phase_rad=0.,jitter_rad=.02,read_noise=.25,adc_bits=10,width=1.):
    """Known steady insertion loss is calibrated electronically; optical alpha stays fixed."""
    rng=np.random.default_rng(seed);alpha=calibration['alpha'];ys=[];clipped=0;count=0
    for i,mode in enumerate(modes):
        phase=phase_rad-rng.normal(size=(len(mode),1))*jitter_rad
        value=width*(mode*np.exp(1j*phase)).real
        value+=rng.normal(size=mode.shape)*math.sqrt(.25*width+read_noise**2)/alpha
        if adc_bits:
            limit=calibration['records'][i]['adc_limit'];step=2*limit/2**adc_bits
            clipped+=int(np.count_nonzero((value<-limit)|(value>=limit)));count+=value.size
            code=np.floor((value+limit)/step).clip(0,2**adc_bits-1);value=-limit+(code+.5)*step
        gain=calibration['records'][i]['gain']*10**(loss_db/20)
        ys.append((value*restores[i]*gain/width).astype(np.float32))
    return ys,clipped/max(1,count)


def score_reads(reads,side,x,W,W4):
    result={};regions=[('full',list(range(side)),list(range(side))),('core',[0,1],[0,1])]
    for name,rows,cols in regions:
        ri=np.concatenate([np.arange(r*64,(r+1)*64) for r in rows]);ci=np.concatenate([np.arange(c*64,(c+1)*64) for c in cols])
        target=x[:,ci]@W[np.ix_(ri,ci)].T;ref=x[:,ci]@W4[np.ix_(ri,ci)].T
        denominator=float(np.linalg.norm(ref-target));ratios=[];tails=[]
        for ys in reads:
            y=np.concatenate([sum(ys[r*side+c] for c in cols) for r in rows],axis=1)
            ratios.append(float(np.linalg.norm(y-target)/denominator))
            per=np.linalg.norm(y-target,axis=1)/np.maximum(1e-30,np.linalg.norm(target,axis=1))
            tails.append(float(np.quantile(per,.95)))
        result[name]=dict(repeat_R=ratios,median_R=float(np.median(ratios)),passes=bool(np.median(ratios)<=1),
                          int4_relative_error=denominator/float(np.linalg.norm(target)),p95_vector_relative_error=float(np.median(tails)))
    return result


def assess(C,side,W,W4,x,encoder,calibration,case,assembly=0,repeats=4):
    source=SourceState(**case.get('source',{}));loss=case.get('loss_db',0.);leakage=case.get('leakage_power',0.)
    seed=450000+assembly;route_seed=460000+assembly*100;scale_reference=calibration['scale_reference']
    modes,restore,input_power=steady_modes(C,side,x,encoder,source,scale_reference,loss,leakage,seed,route_seed)
    powers=[float(np.mean(np.abs(m)**2)) for m in modes];width=case.get('width_tau_encoder',1.)
    transition=case.get('transition','steady');start=case.get('start_tau_encoder',0.)
    if transition!='steady':
        if transition not in ('hold','vector','route','both'):raise ValueError('invalid transition condition')
        for i in range(side*side):
            col=i%side;old=(i-1)%(side*side);oldcol=old%side
            current,_=encoded_field(x[:,col*64:(col+1)*64],encoder,source,scale_reference,seed)
            previous_x=np.roll(x[:,(oldcol if transition=='both' else col)*64:((oldcol if transition=='both' else col)+1)*64],1,axis=0)
            previous,_=encoded_field(previous_x,encoder,source,scale_reference,seed)
            if transition not in ('vector','both'):previous=current
            new_route=route_vector(i,side*side,loss,leakage,route_seed)
            old_route=route_vector(old,side*side,loss,leakage,route_seed) if transition in ('route','both') else new_route
            modes[i],powers[i],input_power[i]=integrated_transition(C,i,current,previous,new_route,old_route,start,width,1.,case.get('router_tau_over_encoder',1.))
    reads=[];clip=[];jitter=math.hypot(.02,case.get('additional_jitter_rad',0.))
    for repeat in range(repeats):
        ys,c=read_modes(modes,restore,calibration,seed=470000+assembly*10000+repeat*1000000,loss_db=loss,
                        phase_rad=case.get('phase_rad',0.),jitter_rad=jitter,width=width)
        reads.append(ys);clip.append(c)
    result=dict(metrics=score_reads(reads,side,x,W,W4),mean_clipped_fraction=float(np.mean(clip)),
                detected_signal_photons_per_mode=[calibration['alpha']**2*width*p for p in powers],
                incident_signal_photons_per_read=[calibration['alpha']**2*width*p for p in input_power],
                completion_time_tau_encoder=start+width if transition!='steady' else None)
    result['passes']=result['metrics']['full']['passes'] and result['metrics']['core']['passes']
    return result
