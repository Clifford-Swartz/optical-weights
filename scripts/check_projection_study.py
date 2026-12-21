"""Check full projection coverage, common benchmarks, sources and model scope."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    names=['projection_oracle.json','projection_mono.json','projection_tiled_compiled.json','projection_mono_compiled.json','projection_full_audit.json']
    names+=['projection_analog.json','projection_envelope_mono.json','projection_envelope_tiled.json','projection_model_variant.json','projection_model_variant_adc10.json']
    data={n:json.loads((OUT/n).read_text()) for n in names};files=set()
    for item in data.values():
        sources=item.get('source_sha256',item.get('specification',{}).get('source_sha256',{}))
        assert sources
        for name,digest in sources.items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'changed source '+name
            files.add(name)
    t=data['projection_tiled_compiled.json'];m=data['projection_mono_compiled.json'];a=data['projection_full_audit.json'];o=data['projection_oracle.json']
    assert t['completed_tiles']==81 and len(t['rows'])==16
    assert len(m['rows'])==12 and len(a['model'])==4
    assert np.isclose(t['int4_error'],m['int4_error'],atol=1e-12,rtol=0)
    assert np.isclose(t['int4_error'],o['int4_error'],atol=1e-12,rtol=0)
    assert t['specification']['calibration']==m['specification']['calibration']==[2304,4352]
    run=ROOT/'runs/_projection_tiles'/t['experiment_key'];phases=np.load(run/'all_phases.npy')
    assert phases.shape==(81,4,64,64) and np.isfinite(phases).all()
    for d in range(4):
        for os in [4,8]:
            assert all((run/f'C_os{os}_device{d}_tile{i}.npy').exists() for i in range(81))
    assert a['matrix_shape']==[576,576] and a['optical_weight_fraction_of_q_proj']==1
    assert a['heldout_vectors']==4096 and all(r['predicted_tokens']==303831 for r in a['model'])
    for name in ['projection_envelope_mono.json','projection_envelope_tiled.json']:
        rows=data[name]['rows'];assert len(rows)==12
        assert {(r['input_bits'],r['adc_bits'],r['photons']) for r in rows}=={(i,d,p) for i in [8,10] for d in [8,10] for p in [1000,3000,10000]}
        assert all(r['passes']==(r['int4_ratio']<=1) for r in rows)
    analog=data['projection_analog.json']
    assert analog['scalar_detector_samples']==5184 and analog['alternative_scalar_adc_conversions']==576
    assert analog['optical_measurements']==81 and len(analog['rows'])==6
    for name in ['projection_model_variant.json','projection_model_variant_adc10.json']:
        v=data[name];assert not v['new_masks'] and v['optical_weight_fraction_of_q_proj']==1
        assert v['predicted_tokens']==303831 and abs(v['baseline_ppl']-a['model'][0]['ppl'])<1e-5
        assert v['matches_int4_q_proj_ppl']==(v['ppl']<=a['model'][1]['ppl'])
    windows={kind:json.loads((OUT/f'projection_window_{kind}.json').read_text()) for kind in ['mono','tiled']}
    for kind,v in windows.items():
        assert v['no_retraining'] and v['same_device_seeds'] and v['pad_factor']==4
        assert v['passes']==(v['int4_ratio']<=1)
    result=dict(full_matrix_shape=[576,576],compiled_tiles=81,all_weights_covered=True,
                reference_transfer_evaluations=81*4*2,common_int4_reference=True,common_calibration=True,
                files_verified=len(files),model_predicted_tokens=303831,
                model_scope='All weights of layer-15 q_proj; other projections and layers digital.',
                compiler_budgets='Different per reported protocol; results do not establish an architecture optimum.',hardware_measurements=0)
    result['analog_adc_reduction_factor']=5184/576
    result['additional_interface_operating_points']=24
    result['higher_precision_model_variants']=2
    result['window_checks']=windows
    result['phase_artifact_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [run/'all_phases.npy',ROOT/'runs/_projection_monolith'/m['experiment_key']/'state.pt']}
    (OUT/'projection_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
