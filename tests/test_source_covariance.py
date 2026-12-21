import math
import numpy as np
import pytest
from owc.source_covariance import disk_correlation_filter


def test_zero_angle_and_mean_reference_fraction():
    assert np.max(abs(disk_correlation_filter(8,1e-3,940e-9,0)-1))==0
    small=disk_correlation_filter(16,1e-3,940e-9,1e-6)
    large=disk_correlation_filter(16,1e-3,940e-9,0.001)
    assert small.mean()>large.mean()>0


def test_covariance_matches_independent_direction_integral():
    # Independent Gauss radial integration and dense azimuthal integration.
    n=10; width=1e-3; wavelength=940e-9; radius=0.0006
    coords=(np.arange(n)-(n-1)/2)*width/n
    y,x=np.meshgrid(coords,coords,indexing="ij")
    nodes,weights=np.polynomial.legendre.leggauss(20)
    direct=np.zeros((n,n),complex)
    for u,w in zip((nodes+1)/2,weights/2):
        r=radius*math.sqrt(u)
        for phi in np.arange(128)*2*math.pi/128:
            field=np.exp(2j*math.pi/wavelength*r*(x*math.cos(phi)+y*math.sin(phi)))
            direct+=w/128*field*np.conj(field.mean())
    analytic=disk_correlation_filter(n,width,wavelength,radius)
    assert np.max(abs(direct.imag))<1e-12
    assert analytic==pytest.approx(direct.real,abs=1e-12)
