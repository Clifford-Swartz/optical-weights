import pytest
from owc.machine_budget import geometry,layout,schedule,timing_scenario,digital_attention,width_scenario
from test_stacked_layer import SHAPES


def test_budget_reproduces_registered_physical_machine():
    g=geometry();a=schedule(SHAPES)
    assert g['module_width_m']==pytest.approx(.00673792)
    assert g['bare_gap_path_m']==pytest.approx(.0770048)
    assert layout(3538944)['plates']==216
    assert a['reads']==864 and a['feasible_control_tau']==6272
    assert a['adc_scalar_conversions']==55296 and a['digital_partial_sum_adds']==50112
    assert a['source_active_lane_tau']==a['source_always_on_lane_tau']==6272


def test_resource_tradeoffs_preserve_work_and_receiver_bottleneck():
    old=schedule(SHAPES)
    for banks in [1,2,4,8,16,64]:
        a=schedule(SHAPES,banks,banks)
        assert a['adc_scalar_conversions']==old['adc_scalar_conversions']
        assert a['optimistic_control_lower_bound_tau']<=a['feasible_control_tau']
        assert a['source_active_lane_tau']<=a['source_always_on_lane_tau']
        assert schedule(SHAPES,banks,1)['feasible_control_tau']==old['feasible_control_tau']
    assert geometry(scale=2)['plate_area_m2']==pytest.approx(4*geometry()['plate_area_m2'])
    assert geometry(scale=2)['bare_module_box_m3']==pytest.approx(16*geometry()['bare_module_box_m3'])
    assert geometry(scale=2)['phase_path_equivalent_m']==geometry()['phase_path_equivalent_m']
    assert timing_scenario(old,1,scale=2)['conditional_static_layer_ns']>timing_scenario(old,1)['conditional_static_layer_ns']


def test_attention_accounts_for_k_and_v_and_context_growth():
    a=digital_attention(1024);b=digital_attention(2048)
    assert a['KV_write_bytes_per_generated_token']==23040
    assert a['ideal_KV_read_bytes_per_generated_token']==23592960
    assert b['QK_and_AV_MACs_per_generated_token']==2*a['QK_and_AV_MACs_per_generated_token']


def test_wider_bank_counts_padding_and_longer_optical_path():
    a=width_scenario(SHAPES,64);b=width_scenario(SHAPES,128)
    assert a['plates']==216 and a['control_tau']==6272 and a['ADC_scalar_conversions']==55296
    assert b['reads']==250 and b['plates']==64
    assert b['padded_matrix_weights']>=b['weights'] and b['gross_module_capacity_weights']>=b['padded_matrix_weights']
    assert b['bare_path_m']==pytest.approx(2*a['bare_path_m'])
