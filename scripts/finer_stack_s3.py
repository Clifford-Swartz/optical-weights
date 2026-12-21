"""Selected finer fields with frozen three-layer factory and all subset PPLs."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from stack_s3_common import ROOT,OUT,config,hashes,write,checked_sources
from study_stack_s3 import machine,matrix_study
from model_stack_s3 import study as model_study


def main():
    torch.set_num_threads(2)
    if (OUT/'finer_controls.json').exists():
        checked_sources(json.loads((OUT/'finer_controls.json').read_text())['source_sha256']);print('S3 FINER CACHED',flush=True);return
    data=machine(8);p=config();selection=[]
    for mid in range(162):
        meta=json.loads((OUT/f'b{mid:03d}_os4.json').read_text());low=np.load(ROOT/meta['transfer']);high=data['matrices'][mid]
        selection.append(dict(module=mid,layer=p['physical_bank_order'][mid//54],relative_grid4_to8=float(np.linalg.norm(low-high)/np.linalg.norm(high))))
    selected=[0,25]
    for layer in p['new_layers']:selected.append(max((r for r in selection if r['layer']==layer),key=lambda r:r['relative_grid4_to8'])['module'])
    changes=[]
    for mid in selected:
        subprocess.run([sys.executable,str(ROOT/'scripts/propagate_stack_s3.py'),'--grid','12','--module',str(mid)],cwd=ROOT,check=True)
        meta=json.loads((OUT/f'b{mid:03d}_os12.json').read_text());base=json.loads((OUT/f'b{mid:03d}_os8.json').read_text())
        for key in ['physical_gaps_m','wavelength_m','shared_shifts','shared_rotations']:assert meta[key]==base[key]
        C=np.load(ROOT/meta['transfer']);changes.append(dict(module=mid,relative_grid8_to12=float(np.linalg.norm(C-data['matrices'][mid])/np.linalg.norm(C))))
    del data;data=machine(8,selected);factory=json.loads((OUT/'factory_os8.json').read_text())['factories'];mix=OUT/'resolution_mix';mix.mkdir(exist_ok=True)
    matrix=matrix_study(data,factory,destination=mix/'matrix.json',only_primary=True)
    model=model_study(data,destination=mix/'model.json',phase_sweep=False,only_primary=True)
    old_matrix=json.loads((OUT/'matrix_os8.json').read_text());old_model=json.loads((OUT/'model_os8.json').read_text())
    rows=[]
    for row in matrix['conditions'][0]['rows']:
        old=next(r for r in old_matrix['conditions'][0]['rows'] if r['layer']==row['layer'] and r['name']==row['name'])
        rows.append(dict(layer=row['layer'],name=row['name'],grid8_R=old['median_R'],mixed12_R=row['median_R'],absolute_change=abs(old['median_R']-row['median_R']),same_classification=old['passes']==row['passes']))
    old_gates={r['subset']:r for r in old_model['subset_gates']}
    paired=[dict(subset=r['subset'],grid8_pass=old_gates[r['subset']]['passes'],mixed12_pass=r['passes'],same_classification=r['passes']==old_gates[r['subset']]['passes']) for r in model['subset_gates']]
    sources=dict(data['sources']);sources.update(hashes([Path(__file__),OUT/'factory_os8.json',OUT/'matrix_os8.json',OUT/'model_os8.json',mix/'matrix.json',mix/'model.json']))
    checked_sources(sources);write(OUT/'finer_controls.json',dict(selected_modules=selected,selection=selection,field_changes=changes,projection_rows=rows,model_decisions=paired,
        maximum_R_change=max(r['absolute_change'] for r in rows),classification_changes=sum(not r['same_classification'] for r in rows)+sum(not r['same_classification'] for r in paired),source_sha256=sources,
        scope='Four selected modules at grid12, other158 at grid8. Factory8 frozen. This is not a complete grid12 qualification.',hardware_measurements=0))
    print('S3 FINER COMPLETE',selected,flush=True)


if __name__=='__main__':main()
