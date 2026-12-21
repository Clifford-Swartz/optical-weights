import pytest
import torch
from owc.layer_tiles import activation_modes,tile_manifest,layer_resources


SHAPES={'q_proj':(576,576),'k_proj':(192,576),'v_proj':(192,576),'o_proj':(576,576),
        'gate_proj':(1536,576),'up_proj':(1536,576),'down_proj':(576,1536)}


def test_full_layer_manifest_and_interface_counts():
    tiles=tile_manifest(SHAPES);r=layer_resources(SHAPES)
    assert len(tiles)==864 and [t['id'] for t in tiles]==list(range(864))
    assert r['weights']==3538944 and r['phase_features']==14155776
    assert r['scalar_detector_results']==55296 and r['digital_additions']==50112
    assert r['scalar_adc_values_after_analog_accumulation']==5184
    assert r['distinct_activation_scalars_with_input_reuse']==3264
    assert sum(t['name']=='down_proj' for t in tiles)==216


def test_full_rank_modes_preserve_loss_and_transfer_gradient():
    g=torch.Generator().manual_seed(5);x=torch.randn(91,8,generator=g,dtype=torch.float64)+.7
    w=torch.randn(6,8,generator=g,dtype=torch.float64)
    modes,info=activation_modes(x,8);a=torch.randn(6,8,generator=g,dtype=torch.float64,requires_grad=True);b=a.detach().clone().requires_grad_()
    def objective(inputs,matrix):
        y=inputs@matrix.T;target=inputs@w.T
        gain=((y*target).sum()/y.square().sum()).detach()
        return (gain*y-target).square().sum()/target.square().sum()
    actual=objective(x,a);expected=objective(modes,b);actual.backward();expected.backward()
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(a.grad,b.grad,atol=1e-12,rtol=1e-12)
    assert info['energy_fraction']==pytest.approx(1.)


def test_uncentered_means_and_truncation_are_explicit():
    x=torch.ones(50,4,dtype=torch.float64)*torch.tensor([1.,2.,3.,4.])
    modes,info=activation_modes(x,1)
    torch.testing.assert_close(modes.T@modes,x.T@x/len(x))
    assert info['energy_fraction']==pytest.approx(1.) and info['rank_99']==1
    with pytest.raises(ValueError):activation_modes(torch.zeros(10,4),2)
