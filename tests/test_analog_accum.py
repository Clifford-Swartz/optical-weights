import numpy as np
import pytest
import torch
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.projection import TileProjection
from owc.analog_accum import AnalogTileProjection


def test_analog_sum_retains_each_measurements_noise():
    settings=BlockSettings(input_bits=0,adc_bits=0,photons=1000,reference_jitter_rad=0,read_noise=.25)
    C=np.array([[.5]]);factory=factory_calibration(C,[1],np.ones((32,1)),np.ones((32,1)),settings)
    blocks=[FrozenOpticalBlock(C,[1],factory,settings,seed=s) for s in [3,4]];boxes=[(0,0,1,1),(0,1,1,1)]
    analog=AnalogTileProjection(blocks,boxes,2,1,{0:10.},adc_bits=0)
    with torch.no_grad():y=analog(torch.zeros(80000,2))
    expected=2*(.25+.25**2)/factory['photon_alpha']**2*factory['gain']**2
    assert float(y.var())==pytest.approx(expected,rel=.025)


def test_intermediate_saturation_is_not_hidden_by_later_cancellation():
    settings=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0)
    blocks=[FrozenOpticalBlock([[c]],[1],{'gain':1.},settings) for c in [1.,-1.]]
    boxes=[(0,0,1,1),(0,1,1,1)];analog=AnalogTileProjection(blocks,boxes,2,1,{0:1.},adc_bits=0)
    x=torch.tensor([[10.,10.]])
    torch.testing.assert_close(TileProjection(blocks,boxes,2,1)(x),torch.zeros(1,1))
    torch.testing.assert_close(analog(x),torch.tensor([[-1.]]))
    assert analog.last_saturation_fraction==1.


def test_refuses_double_quantization():
    settings=BlockSettings(adc_bits=8)
    block=FrozenOpticalBlock([[1.]],[1],{'gain':1.},settings)
    with pytest.raises(ValueError):AnalogTileProjection([block],[(0,0,1,1)],1,1,{0:1.})
