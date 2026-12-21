"""Verify experiment provenance, matched samples and frozen-transfer round trips."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    names=['construction_tolerances.json','construction_confirm_64.json',
           'construction_process_control_64.json','construction_resolution.json','construction_io.json']
    data={n:json.loads((OUT/n).read_text()) for n in names};verified=set()
    for item in data.values():
        sources=item.get('source_sha256',item.get('specification',{}).get('source_sha256',{}))
        assert sources,'missing provenance'
        for name,expected in sources.items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,'changed experiment source: '+name
            verified.add(name)
    confirmation=data['construction_confirm_64.json'];rows=confirmation['rows']
    assert {(r['seed'],r['noise_aware']) for r in rows}=={(s,a) for s in [0,1,2] for a in [False,True]}
    outcomes=0
    for r in rows:
        assert {(e['oversample'],e['multiplier']) for e in r['evaluations']}=={(os,m) for os in [4,8] for m in [0.,.5,1.,2.]}
        for e in r['evaluations']:
            ratios=np.asarray(e['device_ratios']);expected=1 if e['multiplier']==0 else 16
            assert len(ratios)==expected==e['n']
            assert np.isclose(np.median(ratios),e['median_ratio'],atol=1e-12,rtol=0)
            assert np.isclose(np.quantile(ratios,.95),e['p95_ratio'],atol=1e-12,rtol=0)
            outcomes+=len(ratios)
    # The larger matrix must receive the SAME physical-error hypothesis.
    pilot=json.loads((OUT/'buildability_pilot.json').read_text())
    original=next(r for r in pilot['rows'] if r['condition']['name']=='large_quadratic_noise_trained')
    for name,value in original['physical_training_profile'].items():
        assert np.isclose(value,confirmation['specification']['physical_errors'][name],atol=1e-12,rtol=0)
    # Re-gridding baseline exactly reuses the first eight recorded devices.
    baseline=next(r for r in rows if r['noise_aware'] and r['seed']==0)
    for g in data['construction_resolution.json']['rows']:
        if g['oversample']==8 and g['pad_factor']==2:
            e=next(e for e in baseline['evaluations'] if e['oversample']==8 and e['multiplier']==g['multiplier'])
            assert np.allclose(g['device_ratios'],e['device_ratios'][:len(g['device_ratios'])],atol=1e-10,rtol=0)
    io=data['construction_io.json'];roundtrips=0
    for r in rows:
        policy='Robust' if r['noise_aware'] else 'Clean'
        for e in r['evaluations']:
            if e['oversample']!=8 or e['multiplier']==2:continue
            control=next(x for x in io['rows'] if x['policy']==policy and x['seed']==r['seed'] and
                         x['construction_multiplier']==e['multiplier'] and x['name']=='Optics only')
            assert np.isclose(control['median_ratio'],e['median_ratio'],atol=1e-10,rtol=0),'frozen-transfer mismatch'
            assert np.isclose(control['p95_ratio'],e['p95_ratio'],atol=1e-10,rtol=0)
            roundtrips+=1
    result=dict(source_files_verified=len(verified),larger_block_designs=len(rows),
                larger_block_wave_device_evaluations=outcomes,frozen_transfer_round_trips=roundtrips,
                input_readout_operating_points=len(io['rows']),physical_error_units_matched=True,
                numerical_control_devices_matched=True,calibration='train[2304:2560], frozen on validation',
                hardware_measurements=0,created_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'construction_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()
