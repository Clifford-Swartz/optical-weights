"""Physical limiting cases for the source/exposure budget (CPU only)."""
import math

import numpy as np
import pytest

from owc.illumination import (
    C, H, KB, Readout, blackbody_radiance, frequency_bandwidth,
    opd_for_visibility, sunlight_budget, visibility,
)


def readout(**kw):
    args=dict(outputs=576,eta=1e-4,eta_signal=8e-5,ideal_error=0.05,output_energy_ratio=0.9975)
    args.update(kw)
    return Readout(**args)


def test_one_mode_planck_occupation_and_polarization():
    wavelength=940e-9
    p=sunlight_budget(wavelength,0.01,0.1)["usable_w"]
    occupation=1/math.expm1(H*C/(wavelength*KB*5778))
    expected=H*C/wavelength*occupation*frequency_bandwidth(wavelength,0.01)
    assert p == pytest.approx(expected,rel=1e-8)
    assert blackbody_radiance(wavelength)>0


def test_collector_area_growth_then_radiance_cap():
    small=sunlight_budget(940e-9,1,1e-5)
    twice=sunlight_budget(940e-9,1,2e-5)
    big=sunlight_budget(940e-9,1,0.1)
    bigger=sunlight_budget(940e-9,1,1)
    assert twice["usable_w"] == pytest.approx(4*small["usable_w"])
    assert big["usable_w"] == pytest.approx(bigger["usable_w"])
    assert big["usable_w"] < big["collected_band_w"]/2
    lossy=sunlight_budget(940e-9,1,0.1,0.5,0.5,0.5)
    assert lossy["usable_w"] == pytest.approx(big["usable_w"]/8)


def test_homodyne_strong_reference_limit_and_read_units():
    budget=readout(signal_fraction=0.5)
    a,b=budget.noise_coefficients(1e-6,940e-9)
    ns,nl=budget.rates(1e-6,940e-9)
    expected=budget.output_energy_ratio/(4*(budget.eta_signal/budget.eta)*ns)
    assert a == pytest.approx(expected,rel=1e-4)
    assert b == 0
    noisy=readout(signal_fraction=0.5,read_electrons=5)
    _,b=noisy.noise_coefficients(1e-6,940e-9)
    assert b == pytest.approx(budget.output_energy_ratio*50/(4*0.8*ns*nl))


def test_shot_optimal_split():
    optimum=readout()
    best=optimum.time_to_target(1e-9,940e-9,0.09)
    for split in [0.5,0.9,0.99,0.9999]:
        assert readout(signal_fraction=split).time_to_target(1e-9,940e-9,0.09) >= best


def test_exposure_root_scaling_and_floor():
    for noise in [0,3,100]:
        budget=readout(read_electrons=noise)
        t=budget.time_to_target(1e-9,940e-9,0.09,1e9)
        assert budget.error(1e-9,940e-9,t,1e9) == pytest.approx(0.09)
        assert budget.time_to_target(1e-9,940e-9,0.04) is None
        assert budget.error(1e-9,940e-9,1e15) == pytest.approx(budget.ideal_error)
    budget=readout()
    assert budget.time_to_target(2e-9,940e-9,0.09) == pytest.approx(
        budget.time_to_target(1e-9,940e-9,0.09)/2)


def test_coherence_scaling_and_thermal_penalty():
    assert visibility(940e-9,1,0) == 1
    opd=opd_for_visibility(940e-9,1)
    assert visibility(940e-9,1,opd) == pytest.approx(0.99)
    assert opd_for_visibility(940e-9,0.1)/opd == pytest.approx(10,rel=1e-6)
    budget=readout()
    assert budget.error(1e-9,940e-9,0.1,1e9) > budget.error(1e-9,940e-9,0.1)
    assert budget.error(1e-9,940e-9,0.1,coherence=0.5) > budget.error(1e-9,940e-9,0.1)


def test_poisson_balanced_ports_match_variance_formula():
    # Independent port-count limit for a coherent source, finite LO.
    rng=np.random.default_rng(123)
    ns,nl,q=20.0,100.0,0.8
    cross=2*math.sqrt(ns*nl*q)
    plus=rng.poisson((ns+nl+cross)/2,200000)
    minus=rng.poisson((ns+nl-cross)/2,200000)
    relative=(plus-minus-cross)/cross
    assert float(np.var(relative)) == pytest.approx((ns+nl)/(4*ns*nl*q),rel=0.015)


@pytest.mark.parametrize("kw",[
    dict(eta=0),dict(eta_signal=0.1),dict(outputs=0),
    dict(qe=2),dict(read_electrons=-1),dict(signal_fraction=1),
])
def test_invalid_readout(kw):
    with pytest.raises(ValueError):
        readout(**kw)
