import copy
import pytest
from owc.measurement import score_rows


def capture():
    rows=[]
    def row(split,v,target,measured,elapsed=0,repeat='0',condition='steady',channel=0):
        return dict(split=split,route='A',condition=condition,repeat=repeat,elapsed_ns=elapsed,
                    vector_id=v,output_channel=channel,target=target,int4=target+.1,measured=measured)
    rows += [row('calibration','cal1',2,1),row('calibration','cal2',4,2)]
    for t,offset in [(1,.2),(2,.02),(3,.01)]:
        for repeat in ['0','1']:
            rows.append(row('validation','held1',3,1.5+offset,t,repeat,'change_vector'))
    return rows


def test_frozen_gain_and_earliest_tested_stable_result():
    r=score_rows(capture())
    assert r['calibration_gains']['A']==2
    assert r['curves'][0]['earliest_tested_stable_time_ns']['1.0']==2


def test_later_ringing_invalidates_an_early_apparent_settle():
    rows=capture();rows[-1]['measured']=2
    r=score_rows(rows)
    assert r['curves'][0]['earliest_tested_stable_time_ns']['1.0'] is None


def test_rejects_calibration_leakage():
    rows=capture();rows[-1]['vector_id']='cal1'
    with pytest.raises(ValueError,match='overlap'):score_rows(rows)


def test_rejects_transient_calibration():
    rows=capture();rows[0]['condition']='changing'
    with pytest.raises(ValueError,match='steady'):score_rows(rows)


def test_rejects_missing_channels():
    rows=capture()
    extra=copy.deepcopy(rows[0]);extra['output_channel']=1;rows.append(extra)
    with pytest.raises(ValueError,match='partial output'):score_rows(rows)


def test_rejects_changing_target_during_delay_sweep():
    rows=capture();rows[-1]['target']=4
    with pytest.raises(ValueError,match='target / INT4'):score_rows(rows)


def test_rejects_repeated_rows_without_a_repeat_identifier():
    rows=capture();rows.append(copy.deepcopy(rows[-1]))
    with pytest.raises(ValueError,match='duplicate'):score_rows(rows)
