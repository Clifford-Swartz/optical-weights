import pytest
from owc.config import OpticsConfig
from owc.buildability import geometry,noise_profile,physical_profile,conditions


def test_enlargement_separates_fixed_and_quadratic_gaps():
    b=OpticsConfig(P=32,K=4,pitch_wl=4,d_rel=1)
    fixed=geometry(b,4,'fixed');quad=geometry(b,4,'quadratic')
    assert fixed.pitch==quad.pitch==pytest.approx(4*b.pitch)
    assert fixed.gaps()==pytest.approx(b.gaps())
    assert quad.gaps()==pytest.approx([16*x for x in b.gaps()])
    assert fixed.K==quad.K==b.K and fixed.P==quad.P==b.P


def test_absolute_profile_holds_real_dimensions_not_fractional_errors():
    b=OpticsConfig(P=32,K=4,pitch_wl=4,d_rel=1)
    a=geometry(b,4,'quadratic')
    old=physical_profile(b,noise_profile(b,b))
    new=physical_profile(a,noise_profile(b,a))
    assert new==pytest.approx(old)


def test_relative_profile_exposes_what_scaling_does_not_fix():
    b=OpticsConfig(P=32,K=4,pitch_wl=4,d_rel=1)
    a=geometry(b,4,'quadratic')
    old=physical_profile(b,noise_profile(b,b,'relative'))
    new=physical_profile(a,noise_profile(b,a,'relative'))
    assert new['shift_bound_um']==pytest.approx(old['shift_bound_um']*4)
    assert new['gap_bound_um']==pytest.approx(old['gap_bound_um']*16)
    assert new['etch_phase_sigma_rad']==old['etch_phase_sigma_rad']


def test_six_cases_isolate_training_from_geometry():
    cases=conditions()
    assert len(cases)==6
    for s,gap in {(c['scale'],c['gap_strategy']) for c in cases}:
        assert {c['noise_aware'] for c in cases if c['scale']==s and c['gap_strategy']==gap}=={True,False}
