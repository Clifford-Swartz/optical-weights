import pytest
from owc.config import NoiseConfig
from owc.tolerances import isolated_profile,combined_profile,sampled_pass_bracket


def test_isolation_preserves_nominal_process_and_zeroes_other_errors():
    n=NoiseConfig(etch_sigma=.05,shift_px=.25,gap_rel=.005,edge_rounding=.025)
    r=isolated_profile(n,'shift_px',2)
    assert r.shift_px==.5 and r.edge_rounding==.025
    assert r.etch_sigma==r.gap_rel==0
    assert isolated_profile(n,'edge_rounding',0).edge_rounding==0


def test_combined_sweep_does_not_change_expected_edge_process():
    n=NoiseConfig(etch_sigma=.05,shift_px=.25,edge_rounding=.025)
    r=combined_profile(n,0)
    assert r.edge_rounding==.025 and r.etch_sigma==r.shift_px==0
    assert combined_profile(n,2).etch_sigma==.1


def test_bracket_never_interpolates_or_skips_a_failure():
    assert sampled_pass_bracket([(0,.8),(.5,.9),(1,1.2),(2,.9)])==dict(
        nominal_passes=True,largest_tested_pass=.5,first_tested_failure=1,censored=False)
    assert sampled_pass_bracket([(0,1.1),(1,.9)])['largest_tested_pass'] is None
    assert sampled_pass_bracket([(0,.8),(1,.9)])['censored']


def test_bracket_requires_valid_complete_sampling_origin():
    for values in [[],[(1,.8)],[(0,.8),(0,.9)],[(0,float('nan'))]]:
        with pytest.raises(ValueError):sampled_pass_bracket(values)
