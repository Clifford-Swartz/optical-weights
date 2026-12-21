import math
import numpy as np
import torch
from owc.source_routing import SourceState,encoded_field
from owc.packed_runtime import bank_gain,torch_field,hierarchical_route,collected_transfer,exposure_transfers,PackedProjection,make_factory


def test_tensor_encoder_matches_frozen_r1_source_including_zero_leakage():
    rng=np.random.default_rng(1);x=rng.normal(size=(7,64));x[0]=0;e=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    state=SourceState(amplitude_sigma=.0025,channel_phase_sigma=.005,bias_rad=.002,chirp_rad=.025)
    a,s=encoded_field(x,e,state);b,t=torch_field(torch.from_numpy(x),torch.from_numpy(bank_gain(e,state)),state)
    assert np.allclose(a,b.numpy(),atol=1e-14) and np.array_equal(s,t.numpy())
    assert np.linalg.norm(a[0])>0


def test_coarse_and_local_selector_losses_are_passive_with_phase_matching():
    tile={'id':5,'module':1,'port':1};phases=[.4,-.7,.2]
    for out in [False,True]:
        r=hierarchical_route(tile,3,phases,out,total_loss_db=2,local_leak=.01,coarse_leak=.02,ports=4)
        assert set(r)=={0,1}
        assert np.isclose(sum(np.vdot(v,v).real for v in r.values()),10**(-.1))
    matrices=[np.eye(8,dtype=complex)*.2 for _ in range(3)]
    a=hierarchical_route(tile,3,phases,False,0,0,0,ports=4);b=hierarchical_route(tile,3,phases,True,0,0,0,ports=4)
    assert np.allclose(collected_transfer(matrices,phases,b,a,modes=2),np.eye(2)*.2)


def test_two_router_exposure_matches_full_bank_quadrature_and_stale_old_output():
    rng=np.random.default_rng(4);matrices=[]
    for _ in range(3):
        Q,_=np.linalg.qr(rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)));matrices.append(Q*.6)
    phases=[.3,-1.,.7];current={'id':5,'module':1,'port':1};previous={'id':1,'module':0,'port':1}
    kw={'total_loss_db':1.,'local_leak':.01,'coarse_leak':.02,'ports':4}
    A,B,_=exposure_transfers(matrices,phases,current,previous,start=.5,width=.8,tau_encoder=.7,tau_input=1.2,tau_output=.9,route_kwargs=kw,modes=2)
    z=rng.normal(size=(5,2))+1j*rng.normal(size=(5,2));old=rng.normal(size=(5,2))+1j*rng.normal(size=(5,2))
    exact=z@A.T+old@B.T;reference=np.zeros_like(exact)
    an=hierarchical_route(current,3,phases,False,**kw);bn=hierarchical_route(current,3,phases,True,**kw)
    ao=hierarchical_route(previous,3,phases,False,**kw);bo=hierarchical_route(previous,3,phases,True,**kw)
    nodes,weights=np.polynomial.legendre.leggauss(32)
    for node,w in zip(nodes,weights):
        t=.5+(node+1)*.8/2;field=z+(old-z)*np.exp(-t/.7);out=np.zeros_like(exact)
        for m in range(3):
            a=an.get(m,np.zeros(4))+(ao.get(m,np.zeros(4))-an.get(m,np.zeros(4)))*np.exp(-t/1.2)
            b=bn.get(m,np.zeros(4))+(bo.get(m,np.zeros(4))-bn.get(m,np.zeros(4)))*np.exp(-t/.9)
            whole=np.concatenate([field*v for v in a],axis=1);propagated=whole@(matrices[m]*np.exp(1j*phases[m])).T
            out+=sum(propagated[:,p*2:(p+1)*2]*np.conj(b[p]) for p in range(4))
        reference+=w*out/2
    assert np.max(abs(exact-reference))<1e-13
    # Output switching retains a real stale-matrix term even between isolated modules.
    assert np.linalg.norm(B)>0


def test_grouped_projection_matches_serial_reads_and_guarded_first_history():
    rng=np.random.default_rng(5);rows=cols=2;A=(rng.normal(size=(2,2,64,64))+1j*rng.normal(size=(2,2,64,64)))*.003;B=A*.1
    tiles=[{'id':r*cols+c,'row':r*64,'col':c*64} for r in range(rows) for c in range(cols)]
    factory={'alpha':1e20,'adc_limit':2.,'records':{i:{'gain':i+1.,'route_adc_limit':2.} for i in range(4)}}
    x=rng.normal(size=(9,128));encoder=np.ones(64)
    module=PackedProjection(A,B,tiles,128,128,encoder,factory,adc_bits=0,precision=torch.float64);module.noise_enabled=False
    actual=module(torch.from_numpy(x)).numpy();expected=np.zeros_like(actual)
    state=module.source;old=np.sin(state.bias_rad)*bank_gain(encoder,state)[None,:]
    for tile in tiles:
        r,c=tile['row']//64,tile['col']//64;z,s=encoded_field(x[:,c*64:(c+1)*64],encoder,state)
        mode=z@A[r,c].T+old@B[r,c].T
        expected[:,r*64:(r+1)*64]+=(mode*np.exp(.025j)).real*s*(tile['id']+1)*10**(.05)
        old=z
    assert np.allclose(actual,expected,atol=1e-13)
    assert not hasattr(module,'weight')


def test_shared_adc_and_noise_budget_stay_fixed_on_runtime_vectors():
    rng=np.random.default_rng(7);A=np.eye(64)[None,None].astype(complex)*.01;B=np.zeros_like(A)
    tile=[{'id':0,'row':0,'col':0}];factory={'alpha':100.,'adc_limit':.05,'records':{0:{'gain':100.,'route_adc_limit':.01}}}
    module=PackedProjection(A,B,tile,64,64,np.ones(64),factory,case='ideal_steady')
    before=(module.alpha,module.limits.clone(),module.gains.clone());x=torch.from_numpy(rng.normal(size=(10,64))).float()
    module.reset_rng(3);a=module(x);module.reset_rng(3);b=module(x)
    assert torch.equal(a,b);module(x*8)
    assert before[0]==module.alpha and torch.equal(before[1],module.limits) and torch.equal(before[2],module.gains)


def test_factory_uses_one_carrier_and_adc_range_across_different_tiles():
    rng=np.random.default_rng(9);C=np.eye(1024,dtype=complex)*.01;C[64:128,64:128]*=4
    manifest=[{'id':0,'module':0,'port':0,'row':0,'col':0,'name':'q_proj'},
              {'id':1,'module':0,'port':1,'row':64,'col':0,'name':'q_proj'}]
    x=rng.normal(size=(32,64));W={'q_proj':rng.normal(size=(128,64))}
    f=make_factory(manifest,[C],W,{'q_proj':x},np.ones(64))
    assert np.isclose(np.mean(f['route_calibration_photons']),1000)
    assert np.isclose(f['route_calibration_photons'][1]/f['route_calibration_photons'][0],16)
    assert f['records'][1]['route_adc_limit']!=f['adc_limit'] and f['common_adc_range']
    assert len(f['records'])==2 and np.isfinite(f['alpha'])
