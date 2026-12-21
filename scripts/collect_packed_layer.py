"""P2 compact interpretation of registered gates and separate diagnostics."""
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers/packed_p2'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');a=ap.parse_args()
    paths={name:OUT/name for name in ['matrix_os4.json','matrix_os8.json','matrix_os4_factory8.json','model_os8.json','validation_os4.json','validation_os8.json','assessment_progress.json','wave_progress.json','finer_controls.json','device_parity.json']}
    data={name:json.loads(path.read_text()) for name,path in paths.items() if path.exists()}
    complete=all(name in data for name in paths) and data.get('assessment_progress.json',{}).get('stage')=='complete' and data.get('wave_progress.json',{}).get('stage')=='complete'
    if not a.partial:assert complete,'P2 assessment campaign incomplete'
    result=dict(id='P2',complete=complete,hardware_measurements=0,scope='One full 864-tile decoder layer; 54 shared4x4 modules, one source and one receiver bank',
        primary_gate=None,controls=[],numerical=[],source_sha256={str(path.relative_to(ROOT)):sha(path) for path in paths.values() if path.exists()},
        collector_sha256=sha(__file__),created_utc=datetime.now(timezone.utc).isoformat())
    fine=data.get('matrix_os8.json');model=data.get('model_os8.json')
    if fine:
        result['primary_matrix_gate']=fine['primary_passes'];result['construction_rows']=fine['construction'];result['factory']=fine['factory'];result['clock']=fine['clock']
        result['primary_source_carrier_energy_floor_joule_per_layer']=fine['source_carrier_energy_floor_joule_per_layer']
        lengths=[]
        for mid in range(54):
            meta=json.loads((OUT/f'm{mid:02d}_os8.json').read_text());lengths.append(sum(meta['physical_gaps_m']))
        result['optical_flight_boundary']=dict(bare_five_gap_path_length_min_m=min(lengths),bare_five_gap_path_length_max_m=max(lengths),
            bare_five_gap_delay_min_ns=min(lengths)/299792458*1e9,bare_five_gap_delay_max_ns=max(lengths)/299792458*1e9,
            note='The6272tau accounting covers control/exposure intervals only. Actual command timing must add/schedule optical and routing delay plus digital work. No absolute clock is qualified.')
        for condition in fine['conditions']:
            option=condition['option'];model_rows=[] if not model else [r for r in model['rows'] if r['name']==option]
            evaluated=len(model_rows)==3;quality=evaluated and all(r['matches_int4'] for r in model_rows)
            clipping=max(s['clipped_fraction'] for row in condition['rows'] for s in row['statistics'])
            result['controls'].append(dict(option=option,matrix_gate=condition['passes_all_projections'],model_evaluated=evaluated,model_gate=quality if evaluated else None,
                joint_gate=condition['passes_all_projections'] and quality if evaluated else None,
                worst_projection_R=max(row['median_R'] for row in condition['rows']),
                projection_R={row['name']:row['median_R'] for row in condition['rows']},
                model_ppl=[r['ppl'] for r in model_rows],largest_clipped_fraction=clipping,
                source_carrier_energy_floor_joule_per_layer=fine['source_carrier_energy_floor_joule_per_layer']*condition['settings']['power_multiplier']))
        primary=next(c for c in result['controls'] if c['option']=='primary');result['primary_gate']=primary['joint_gate']
        if model:
            result['original_ppl']=next(r['ppl'] for r in model['rows'] if r['name']=='Original');result['int4_ppl']=next(r['ppl'] for r in model['rows'] if r['name']=='INT4')
            for row in model['rows']:assert row['predicted_tokens']==303831 and row['windows']==297
            old=json.loads((ROOT/'reports/system_levers/layer_audit_os8.json').read_text())['model_protocol']
            assert old['original_state_sha256']==model['protocol']['original_state_sha256'],'model changed since L1'
            assert old['token_ids_sha256']==model['protocol']['token_ids_sha256'],'test tokens changed since L1'
            result['model_and_test_ids_match_L1']=True
    if fine and 'matrix_os4_factory8.json' in data:
        low=data['matrix_os4_factory8.json'];assert low['factory_reference_grid']==8
        for high_condition in fine['conditions']:
            low_condition=next(c for c in low['conditions'] if c['option']==high_condition['option'])
            for high in high_condition['rows']:
                row=next(r for r in low_condition['rows'] if r['name']==high['name'])
                result['numerical'].append(dict(option=high_condition['option'],projection=high['name'],grid4_R=row['median_R'],grid8_R=high['median_R'],
                    absolute_R_change=abs(row['median_R']-high['median_R']),same_classification=row['passes']==high['passes']))
        result['largest_fixed_calibration_R_change']=max(r['absolute_R_change'] for r in result['numerical'])
        result['grid4_to8_classification_changes']=sum(not r['same_classification'] for r in result['numerical'])
    if 'finer_controls.json' in data:
        f=data['finer_controls.json'];result['selected_grid12_controls']=dict(selected_modules=f['selected_modules'],
            maximum_projection_R_change=f['maximum_projection_R_change'],projection_classification_changes=f['projection_classification_changes'],model_controls=f['model_controls'])
        result['selected_numerical_controls_preserve_primary_decision']=f['projection_classification_changes']==0 and all(r['same_classification'] for r in f['model_controls'])
    if complete:
        for name in ['matrix_os4.json','matrix_os8.json','matrix_os4_factory8.json']:assert data[name]['complete']
        v=data['validation_os8.json'];assert v['modules_verified']==54 and v['source_parts_verified']==864 and v['primary_prediction_replays']==28 and len(v['field_spots'])==3
        assert data['validation_os4.json']['factory_replay_exact'] and v['factory_replay_exact']
        assert result['primary_gate'] is not None
        for filename,item in data.items():
            if 'source_sha256' in item:
                for name,digest in item['source_sha256'].items():assert sha(ROOT/name)==digest,'changed P2 input '+name
        result['validation']=dict(wave_modules=108,wave_source_parts=1728,primary_saved_predictions_checked=56,full_wave_independent_spots=3,
            factory_replays_exact=2,registered_primary_unchanged=True,attention_and_other_model_layers_digital=True,
            primary_runtime_replay_completed=any(r['stage']=='primary_runtime_replay' and r['returncode']==0 for r in data['assessment_progress.json']['actions']))
        assert result['validation']['primary_runtime_replay_completed']
        result['validation']['CPU_GPU_projection_comparisons']=len(data['device_parity.json']['rows'])
        result['validation']['maximum_CPU_GPU_relative_output_difference']=data['device_parity.json']['maximum_relative_output_difference']
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','numerical','controls']}),flush=True)


if __name__=='__main__':main()
