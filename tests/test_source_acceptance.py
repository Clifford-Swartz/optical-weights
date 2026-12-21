"""Physical checks for correlated reference / incoherent mixture handling."""
import numpy as np
import pytest
import torch

from owc.config import OpticsConfig
from owc.system import OpticalSystem
from owc.source_acceptance import cross_response,mix_cross_responses,trapezoid_weights


def test_incoherent_cross_responses_can_cancel_without_cancelling_power():
    # Separate wavelength components with opposite signal/LO relative phase.
    responses=[np.ones((2,3),complex),-np.ones((2,3),complex)]
    assert np.max(abs(mix_cross_responses(responses,[1,1])))==0
    assert np.mean([np.abs(r)**2 for r in responses])==1
    assert np.max(abs(mix_cross_responses(responses,[1,0])-responses[0]))==0


def test_uniform_disk_radial_area_weights():
    r=np.array([0,1,2,3.])
    weights=trapezoid_weights(r*r)
    # Mean r^2 over a radius-3 disk is R^2/2.
    assert float(weights@(r*r))==pytest.approx(4.5)
    assert weights.sum()==pytest.approx(1)


@pytest.mark.parametrize("w",[[0,0],[-1,1],[np.nan,1]])
def test_bad_weights(w):
    with pytest.raises(ValueError):
        mix_cross_responses([1,2],w)


def test_colocated_encoder_detector_cotilt_cancels_source_tilt():
    cfg=OpticsConfig(P=16,K=0,oversample=2,pad_factor=2,levels=16,d_rel=0,
                     in_fill=1,out_fill=1,dtype="complex128")
    system=OpticalSystem(cfg,N=4,M=4,device="cpu")
    inputs=torch.tensor([[1.,2.,-1.,0.5],[0.3,-0.6,0.9,-1.2]],dtype=torch.float64)
    center=cross_response(system,inputs,cfg.wavelength,chunk=1)
    tilted=cross_response(system,inputs,cfg.wavelength,0.01,-0.005,chunk=1)
    direct=system(inputs,return_complex=True).detach().numpy()
    assert center["fixed"]==pytest.approx(direct,abs=1e-12)
    assert tilted["cotilt"]==pytest.approx(direct,abs=1e-12)
    assert np.linalg.norm(tilted["fixed"])<np.linalg.norm(direct)
    assert tilted["eta_region"]==pytest.approx(center["eta_region"])
    other=cross_response(system,inputs,cfg.wavelength*1.02,chunk=2)
    assert other["fixed"]==pytest.approx(direct,abs=1e-12)


def test_cotilt_reference_matches_free_space_angular_carrier():
    # A periodic plane wave must survive a nonzero propagation distance when
    # interfered with the same freely propagated plane wave in the reference.
    cfg=OpticsConfig(P=16,K=0,oversample=2,pad_factor=1,levels=16,d_rel=20,
                     in_fill=1,out_fill=1,band_limit=False,dtype="complex128")
    system=OpticalSystem(cfg,N=1,M=1,device="cpu")
    inputs=torch.tensor([[1.0],[-0.7]],dtype=torch.float64)
    sx=cfg.wavelength/(cfg.n*cfg.dx)  # one exact transverse FFT bin
    response=cross_response(system,inputs,cfg.wavelength,sx,0,chunk=1)
    central=cross_response(system,inputs,cfg.wavelength,chunk=1)
    assert response["cotilt"]==pytest.approx(central["fixed"],abs=2e-12)
    assert np.linalg.norm(response["fixed"])<1e-12
