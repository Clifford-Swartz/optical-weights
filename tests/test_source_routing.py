from copy import deepcopy
import math
import numpy as np
import pytest
from owc.source_routing import (SourceState,encoded_field,route_vector,route_matrix,
    integrated_transition,exposure_weight,make_calibration,read_modes)


def test_fixed_carrier_restores_scale_only_after_readout():
    x=np.array([[.25,-.5,1.],[2.,-4.,8.]])
    z,s=encoded_field(x,np.ones(3));assert np.array_equal(z[0],z[1])
    assert s[1,0]==8*s[0,0]
    z2,s2=encoded_field(x,np.ones(3),SourceState(architecture='scaled'),scale_reference=2)
    assert np.array_equal(z2[1],8*z2[0]);assert np.array_equal(s2,np.full((2,1),2.))
    assert np.allclose(z*s,z2*s2)


def test_bounded_source_and_carrier_redistribution_preserve_power_budget():
    rng=np.random.default_rng(2);x=rng.normal(size=(80,64));e=rng.uniform(.9,1.1,64)*np.exp(1j*rng.normal(size=64))
    for bias in [-.4,0,.4]:
        state=SourceState(bias_rad=bias,gamma=.7,chirp_rad=.4,amplitude_sigma=.3,channel_phase_sigma=.2)
        z,_=encoded_field(x,e,state)
        assert np.max(np.sum(abs(z)**2,axis=1))<=np.sum(abs(e)**2)*(1+1e-12)
    with pytest.raises(ValueError):encoded_field(x,e,SourceState(gamma=0))


def test_routes_conserve_declared_power_including_total_wrong_port_leakage():
    for f in [0,.01,.3,1]:
        r=route_vector(3,16,loss_db=3,leakage_power=f)
        assert np.isclose(np.vdot(r,r).real,10**(-.3))
        assert np.isclose(np.sum(abs(r[np.arange(16)!=3])**2),10**(-.3)*f)


def test_exposure_integrates_field_and_power_with_encoder_router_cross_term():
    rng=np.random.default_rng(3);Q,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    a=rng.normal(size=(7,2))+1j*rng.normal(size=(7,2));b=rng.normal(size=(7,2))+1j*rng.normal(size=(7,2))
    new=route_vector(1,2);old=route_vector(0,2);start=.3;width=.8;te=.7;tr=1.4
    mean,power,incident=integrated_transition(Q,1,a,b,new,old,start,width,te,tr)
    ts=np.linspace(start,start+width,4001);values=[];inputs=[]
    for t in ts:
        z=a+(b-a)*np.exp(-t/te);r=new+(old-new)*np.exp(-t/tr)
        values.append(z@route_matrix(Q,1,r,2).T);inputs.append(np.mean(np.sum(abs(z)**2,axis=1))*np.vdot(r,r).real)
    values=np.asarray(values);reference=np.trapezoid(values,ts,axis=0)/width
    assert np.allclose(mean,reference,atol=2e-8)
    assert abs(power-np.trapezoid(np.mean(abs(values)**2,axis=(1,2)),ts)/width)<2e-8
    assert abs(incident-np.trapezoid(inputs,ts)/width)<2e-8
    assert power*2<=incident+1e-12
    assert power>=np.mean(abs(mean)**2)-1e-12
    assert exposure_weight(0,start,width)==1


def test_loss_compensation_cannot_restore_missing_photons_or_noise_margin():
    n=8000;mode=np.zeros((n,2),dtype=complex);restore=np.ones((n,1))
    cal={'alpha':50.,'records':[{'gain':1.,'adc_limit':1.}]};before=deepcopy(cal)
    a,_=read_modes([mode],[restore],cal,seed=8,jitter_rad=0,adc_bits=0,loss_db=0)
    b,_=read_modes([mode],[restore],cal,seed=8,jitter_rad=0,adc_bits=0,loss_db=20*math.log10(2))
    assert np.allclose(b[0],2*a[0]);assert cal==before
    assert abs(float(np.std(a[0]))-math.sqrt(.25+.25**2)/50)<.0003


def test_one_common_carrier_not_one_photon_renormalization_per_route():
    rng=np.random.default_rng(9);C=np.eye(256)*.1
    for i in range(4):C[i*64:(i+1)*64,i*64:(i+1)*64]*=i+1
    W=rng.normal(size=(128,128));x=rng.normal(size=(32,128))
    fixed=make_calibration(C,2,W,x,np.ones(64))
    p=fixed['route_detected_photons'];assert max(p)>10*min(p)
    assert np.isclose(np.mean(p),1000)
    scaled=make_calibration(C,2,W,x,np.ones(64),state=SourceState(architecture='scaled'),carrier_alpha=fixed['alpha'])
    assert scaled['alpha']==fixed['alpha']
