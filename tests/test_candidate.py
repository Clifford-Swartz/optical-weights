import numpy as np
import pytest
import torch
from owc.candidate import BlockSettings,factory_calibration,FrozenOpticalBlock,HybridTileLinear


def exact_block(C):
    s=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
    cal={'gain':1.,'adc_limit':1.,'photon_alpha':None,'settings':{'photons':0}}
    return FrozenOpticalBlock(C,np.ones(np.shape(C)[1]),cal,s)


def test_digital_complement_reconstructs_dense_layer_without_counting_tile_twice():
    g=torch.Generator().manual_seed(7);w=torch.randn(7,9,generator=g);b=torch.randn(7,generator=g)
    x=torch.randn(2,11,9,generator=g);block=exact_block(w[2:5,3:7])
    hybrid=HybridTileLinear(w,block,b,row=2,col=3)
    assert torch.count_nonzero(hybrid.digital_weight[2:5,3:7])==0
    torch.testing.assert_close(hybrid(x),torch.nn.functional.linear(x,w,b),atol=2e-6,rtol=2e-6)


def test_factory_calibration_recovers_scale_from_only_supplied_calibration_rows():
    x=np.random.default_rng(4).normal(size=(100,3));c=np.array([[.2,.1,-.3],[.4,.5,.6]])
    s=BlockSettings(input_bits=0);cal=factory_calibration(c,np.ones(3),x,3*x@c.T,s)
    assert cal['gain']==pytest.approx(3.)
    assert cal['photon_alpha']**2*cal['mode_power']==pytest.approx(1000.)


def test_factory_photon_scale_stays_fixed_on_zero_runtime_inputs():
    s=BlockSettings(input_bits=0,adc_bits=0,photons=1000,reference_jitter_rad=0,read_noise=.25)
    cal=factory_calibration([[.5]],[1.],np.ones((32,1)),np.ones((32,1)),s)
    block=FrozenOpticalBlock([[.5]],[1.],cal,s,seed=9)
    y=block(torch.zeros(80000,1));expected=(.25+.25**2)/cal['photon_alpha']**2*cal['gain']**2
    assert float(y.var())==pytest.approx(expected,rel=.025)
    assert torch.isfinite(y).all()


def test_reset_restores_noise_stream():
    s=BlockSettings(input_bits=0,adc_bits=0)
    cal=factory_calibration([[.5]],[1.],np.ones((32,1)),np.ones((32,1)),s)
    block=FrozenOpticalBlock([[.5]],[1.],cal,s,seed=11);x=torch.ones(20,1)
    a=block(x);block.reset_rng();torch.testing.assert_close(a,block(x),atol=0,rtol=0)


def test_rejects_invalid_calibration_and_physical_settings():
    with pytest.raises(ValueError):BlockSettings(photons=float('nan')).validate()
    with pytest.raises(ValueError):BlockSettings(input_bits=1).validate()
    with pytest.raises(ValueError):factory_calibration([[0.]],[1.],[[1.]],[[1.]],BlockSettings())
