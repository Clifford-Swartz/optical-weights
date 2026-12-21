import numpy as np
import pytest
from owc.levers import (fit_gain, fixed_score, relative_error, quantize_midrise,
                       magnitude_encode, homodyne_draw, transition_field, signed_encode, outlier_split)


def test_gain_is_fitted_on_calibration_not_hidden_test_targets():
    g=fit_gain(np.array([1.,2.]),np.array([2.,4.]))
    held=np.array([3.,4.])
    score=fixed_score(held,held*3,g,.1)
    assert g == 2
    assert score['error'] == pytest.approx(1/3)


def test_half_field_is_quarter_power_and_brightness_is_not_field():
    x=np.array([[1.,.5,-.5,0.]])
    y=magnitude_encode(x,4,'brightness_unaware')
    assert y[0,1]**2 == pytest.approx(8/15)
    f=magnitude_encode(x,4,'field')
    assert f[0,1] == pytest.approx(8/15)
    assert f[0,2] == -f[0,1]
    assert f[0,3] == 0


def test_calibrated_intensity_lut_uses_nearest_available_field():
    x=np.array([[1.,.11,.31,.81]])
    actual=magnitude_encode(x,4,'intensity_calibrated')
    levels=np.sqrt(np.arange(16)/15)
    nearest=levels[np.abs(x[...,None]-levels).argmin(-1)]
    np.testing.assert_allclose(actual,nearest)


def test_midrise_adc_bounds_and_saturation():
    y=quantize_midrise(np.array([-2,-1,0,1,2.]),1.,2)
    np.testing.assert_allclose(y,[-.75,-.75,.25,.75,.75])


def test_shot_noise_amplitude_scales_as_inverse_sqrt_photons():
    c=np.ones((200,4),complex)
    a=homodyne_draw(c,c,100,seed=1)-1
    b=homodyne_draw(c,c,400,seed=1)-1
    np.testing.assert_allclose(a,2*b,atol=3e-16)


def test_common_reference_rotation_exposes_imaginary_quadrature():
    c=np.array([[1+2j]])
    rotated=np.real(c*np.exp(-1j*np.pi/2))
    assert rotated[0,0] == pytest.approx(2)


def test_settling_starts_at_old_field_and_converges_to_new():
    p=np.array([1+0j]);t=np.array([-1+0j])
    np.testing.assert_allclose(transition_field(p,t,0,1,1),p)
    np.testing.assert_allclose(transition_field(p,t,100,1,1),t)
    assert abs(transition_field(p,t,1,1,1)-t) > abs(transition_field(p,t,5,1,1)-t)


def test_signed_encoder_matches_repository_dac_convention():
    import torch
    from owc.noise import apply_dac
    x=np.array([[0.,1.,-.23,.56],[.02,0.,-.1,.3]])
    np.testing.assert_allclose(signed_encode(x,4),apply_dac(torch.tensor(x),4,True).numpy())


def test_hybrid_bypass_preserves_exact_linear_map_and_counts_selected_columns_only():
    x=np.array([[1.,2.,3.],[-1.,.3,.7]])
    w=np.array([[2.,3.,5.],[7.,11.,13.]])
    optical,digital=outlier_split(x,w,[1])
    np.testing.assert_allclose(optical@w.T+digital,x@w.T)
    np.testing.assert_allclose(digital,x[:,1:2]@w[:,1:2].T)
    np.testing.assert_array_equal(optical[:,1],0)


def test_hybrid_rejects_duplicate_columns_that_would_double_count():
    with pytest.raises(ValueError):outlier_split(np.ones((2,3)),np.ones((2,3)),[1,1])


def test_fixed_carrier_and_digital_rescale_preserve_clean_linear_field():
    rng=np.random.default_rng(4)
    x=rng.normal(size=(10,6))*np.arange(1,11)[:,None]
    c=rng.normal(size=(3,6))+1j*rng.normal(size=(3,6))
    q=signed_encode(x,8);a=np.max(np.abs(x),axis=1,keepdims=True)
    np.testing.assert_allclose((q/a@c.T)*a,q@c.T,rtol=1e-14,atol=1e-14)
