"""S3 primary decision, diagnostic separation and bounded numerical conclusions."""
import json
from pathlib import Path
from stack_s3_common import ROOT,OUT,CONFIG,hashes,write,checked_sources


def main():
    names=['protocol.json','inputs.json','compiled.json','factory_os8.json','matrix_os8.json','matrix_os4.json','model_os8.json','validation.json','finer_controls.json']
    data={n:json.loads((OUT/n).read_text()) for n in names};checked_sources(data['protocol.json']['source_sha256'])
    for n in ['inputs.json','matrix_os8.json','matrix_os4.json','model_os8.json','validation.json','finer_controls.json']:checked_sources(data[n]['source_sha256'])
    for n in ['compiled.json','matrix_os8.json','matrix_os4.json','model_os8.json']:assert data[n]['complete']
    v=data['validation.json'];assert v['module_grid_records']==324 and v['source_parts']==5184 and v['prediction_replays']==168 and v['factory_replays']==4 and len(v['wave_spots'])==6 and len(v['device_parity'])==9
    checked_sources(v['artifact_sha256']);primary=data['matrix_os8.json']['conditions'][0];model=data['model_os8.json'];finer=data['finer_controls.json'];comparisons=[]
    for high in data['matrix_os8.json']['conditions']:
        low=next(c for c in data['matrix_os4.json']['conditions'] if c['mode']==high['mode'])
        for r in high['rows']:
            old=next(o for o in low['rows'] if o['layer']==r['layer'] and o['name']==r['name'])
            comparisons.append(dict(mode=high['mode'],layer=r['layer'],name=r['name'],absolute_R_change=abs(r['median_R']-old['median_R']),same_classification=r['passes']==old['passes']))
    result=dict(id='S3',complete=True,hardware_measurements=0,scope='Three genuine compiled layers14,15,16; shared global64-mode input/receiver banks; all other layers and attention digital',
        primary_matrix_gate=primary['passes'],primary_model_gate=model['primary_model_gate'],primary_joint_gate=primary['passes'] and model['primary_model_gate'],
        selected_finer_decisions_preserved=finer['classification_changes']==0,all_numerical_decisions_preserved=finer['classification_changes']==0 and all(r['same_classification'] for r in comparisons),
        projection_rows=primary['rows'],model_rows=model['rows'],subset_gates=model['subset_gates'],resolution=comparisons,
        selected_grid12_modules=finer['selected_modules'],selected_finer_maximum_R_change=finer['maximum_R_change'],validation={k:v for k,v in v.items() if k not in ['source_sha256','artifact_sha256']},
        source_sha256=hashes([OUT/n for n in names]+[Path(__file__),CONFIG]))
    result['qualified_primary_simulation']=result['primary_joint_gate'] and result['all_numerical_decisions_preserved']
    write(OUT/'summary.json',result);print('S3 COMPLETE; primary joint gate',result['primary_joint_gate'],'numerics',result['all_numerical_decisions_preserved'],flush=True)


if __name__=='__main__':main()
