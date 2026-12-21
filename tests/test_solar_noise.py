"""Physical moment and scaling checks independent of the propagation model."""
import numpy as np
import pytest
from owc.solar_noise import balanced_moments,noise_budget,exposure_to_target,sample_disk_field


def test_thermal_balanced_counts_match_gaussian_poisson_experiment():
    rng=np.random.default_rng(812)
    s,l,q=3.,7.,2.+1.j
    z=(rng.normal(size=250000)+1j*rng.normal(size=250000))/np.sqrt(2)
    w=(rng.normal(size=len(z))+1j*rng.normal(size=len(z)))/np.sqrt(2)
    a=np.sqrt(s)*z
    b=np.conj(q)/np.sqrt(s)*z+np.sqrt(l-abs(q)**2/s)*w
    plus=rng.poisson(abs(a+b)**2/2)
    minus=rng.poisson(abs(a-b)**2/2)
    mean,var=balanced_moments(s,l,q)
    assert np.mean(plus-minus)==pytest.approx(mean,abs=.04)
    assert np.var(plus-minus)==pytest.approx(var,rel=.015)


def test_perfect_quadrature_phase_has_no_thermal_difference_noise():
    mean,var=balanced_moments(2.,8.,4.j)
    assert mean==0
    assert var==10


def test_unmatched_bucket_photons_raise_noise_without_changing_mean():
    mean,v=balanced_moments(2,4,1+0j)
    mean2,v2=balanced_moments(2,4,1+0j,signal_bucket=12)
    assert mean==mean2
    assert v2-v==10
    with pytest.raises(ValueError):
        balanced_moments(1,1,2)


def test_exact_source_power_and_qe_scaling_in_photon_limited_case():
    q=np.ones((3,2),complex)*.1
    t=q.real.copy()
    k=np.ones(3)*2
    def budget(rate,qe):
        return noise_budget(q,1,t,k,rate,np.ones_like(t)*rate*.1,
                            np.zeros_like(t),rate,.7,qe=qe,read_e=0)
    a=budget(100,1)
    b=budget(200,1)
    half=budget(100,.5)
    assert b["shot_a_s"]==pytest.approx(a["shot_a_s"]/2)
    assert half["shot_a_s"]==pytest.approx(2*a["shot_a_s"])
    assert exposure_to_target(.1,.2,3,4)>0
    assert exposure_to_target(.2,.1,3,4) is None


def test_angular_field_quadrature_reference_fraction_converges():
    f,r4=sample_disk_field(64,.00216576,940e-9,.00465,14,pad=4)
    _,r8=sample_disk_field(64,.00216576,940e-9,.00465,14,pad=8)
    assert r4==pytest.approx(r8,rel=.01)
    assert f.shape==(64,64)
    assert np.mean(abs(f)**2)==pytest.approx(1,rel=.15)


def test_coherent_limit_matches_independent_homodyne_budget():
    from owc.illumination import Readout,H,C
    eta=.02;rate=400.;split=.8;wavelength=940e-9
    q=np.ones((1,2),complex)*np.sqrt(eta/2)
    direct=noise_budget(q,1,q.real,np.ones(1),rate,
                       np.ones((1,2))*rate*eta/2,np.zeros((1,2)),
                       rate,split,qe=.7,signal_t=.8,reference_t=.8,read_e=0)
    simple=Readout(outputs=2,eta=eta,eta_signal=eta,ideal_error=0,
                   output_energy_ratio=1,qe=.7,signal_transmission=.8,
                   reference_transmission=.8,signal_fraction=split)
    a,b=simple.noise_coefficients(rate*H*C/wavelength,wavelength)
    assert direct["shot_a_s"]==pytest.approx(a)
