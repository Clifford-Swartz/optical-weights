import math
import pytest
from owc.sharing import Stage, Resources, tasks, simulate, geometry_scale, photon_cost


def test_parallel_banks_do_not_shorten_a_dependency_chain():
    chain = [Stage(str(i), 12, 12) for i in range(5)]
    assert simulate(chain, Resources(input_width=12, output_width=12, encoder_banks=8,
                                     readout_banks=8, latency_us=5))['optical_us'] == 25


def test_pipeline_interval_is_not_result_latency():
    job = [Stage('wide', 1, 4)]
    r = Resources(input_width=1, output_width=1, latency_us=10,
                  encoder_interval_us=1, readout_interval_us=1)
    assert simulate(job, r)['optical_us'] == 13


def test_readout_pool_limits_encoder_parallelism():
    s = [Stage('wide', 1, 8)]
    r = Resources(input_width=1, output_width=1, encoder_banks=8, readout_banks=1,
                  latency_us=5, readout_interval_us=5)
    assert simulate(s, r)['optical_us'] == 40


def test_broadcast_reserves_real_detectors_and_same_input_only():
    same = Stage('experts_up', 12, 12, 4, True)
    distinct = Stage('experts_down', 12, 12, 4, False)
    r = Resources(input_width=12, output_width=12, broadcast=4, readout_banks=4)
    assert list(tasks(same,r)) == [4]
    assert list(tasks(distinct,r)) == [1]*4
    assert simulate([same],r)['readout_busy_us'] == 4
    assert list(tasks(same,Resources(input_width=12,output_width=12,broadcast=4))) == [1]*4


def test_no_broadcast_reproduces_ordinary_tiling_and_padding():
    r = Resources(input_width=12,output_width=12)
    assert simulate([Stage('edge',13,25,2)],r)['tile_evaluations'] == 12
    assert r.arrays12 == 1
    assert Resources().arrays12 == 342


def test_dual_rail_counts_physical_channels():
    s = Stage('input',12,12)
    r = Resources(input_width=12,output_width=12,rails=2)
    assert list(tasks(s,r)) == [1,1]
    assert r.arrays12 == 1


def test_photon_accounting_conserves_fanout_and_route_loss():
    one=photon_cost(4096,1000,1e-4)
    four=photon_cost(4096,1000,1e-4,branches=4)
    loss=photon_cost(4096,1000,1e-4,route_loss_db=10)
    assert four['source_signal_j'] == pytest.approx(4*one['source_signal_j'])
    assert four['fixed_source_photon_fraction'] == .25
    assert loss['source_signal_j'] == pytest.approx(10*one['source_signal_j'])


def test_transverse_scaling_is_quadratic_in_gap_not_height():
    s=geometry_scale(4e-6,10,[.01,.02])
    assert s['pitch'] == pytest.approx(40e-6)
    assert s['gaps'] == pytest.approx([1,2])
    assert s['depth_factor'] == 1


@pytest.mark.parametrize('kw',[{'rails':0},{'latency_us':0},{'readout_interval_us':2}, {'encoder_banks':0}])
def test_bad_resource_contract(kw):
    with pytest.raises(ValueError): Resources(**kw)
