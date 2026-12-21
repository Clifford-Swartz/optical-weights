"""Selected grid-12 checks on the integrated P2 runtime, with frozen factory8.

Select the anchor and the non-anchor module with largest raw grid4-to8 transfer
change. Selection is numerical, not based on improving validation quality. All
other module fields stay at grid8; this is not a complete grid12 qualification.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
import study_packed_layer as engine
from study_packed_layer import ROOT,OUT,NAMES,load_inputs,prepare_projection,modules_for,reset
from model_packed_lowmemory import model_study as memory_model_study


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2);data=load_inputs(8);factory_path=OUT/'factory_os8.json';factory=json.loads(factory_path.read_text())['factory']
    original=json.loads((OUT/'matrix_os8.json').read_text());model=json.loads((OUT/'model_os8.json').read_text())
    selection=[];sources=dict(data['sources']);sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__);sources[str(factory_path.relative_to(ROOT))]=sha(factory_path)
    for path in [OUT/'matrix_os8.json',OUT/'model_os8.json']:sources[str(path.relative_to(ROOT))]=sha(path)
    sources['scripts/model_packed_lowmemory.py']=sha(ROOT/'scripts/model_packed_lowmemory.py')
    for mid in range(54):
        path=OUT/f'm{mid:02d}_os4.json';meta=json.loads(path.read_text());cp=ROOT/meta['transfer'];C=np.load(cp)
        value=float(np.linalg.norm(C-data['matrices'][mid])/np.linalg.norm(data['matrices'][mid]));selection.append(dict(module=mid,relative_grid4_to8_transfer_change=value))
        sources[str(path.relative_to(ROOT))]=sha(path);sources[str(cp.relative_to(ROOT))]=sha(cp)
    worst=max((r for r in selection if r['module']!=0),key=lambda r:r['relative_grid4_to8_transfer_change'])['module'];selected=[0,worst];fields=[]
    for mid in selected:
        command=[sys.executable,str(ROOT/'scripts/run_packed_streamed.py'),'--module',str(mid),'--grid','12']
        subprocess.run(command,cwd=ROOT,check=True)
        path=OUT/f'm{mid:02d}_os12.json';meta=json.loads(path.read_text());base=json.loads((OUT/f'm{mid:02d}_os8.json').read_text())
        assert meta['physical_gaps_m']==base['physical_gaps_m'] and meta['wavelength_m']==base['wavelength_m']
        assert meta['shared_shifts']==base['shared_shifts'] and meta['shared_rotations']==base['shared_rotations']
        cp=ROOT/meta['transfer'];assert sha(cp)==meta['transfer_sha256'];C=np.load(cp)
        fields.append(dict(module=mid,relative_grid8_to12_transfer_change=float(np.linalg.norm(C-data['matrices'][mid])/np.linalg.norm(C))))
        data['matrices'][mid]=C;sources[str(path.relative_to(ROOT))]=sha(path);sources[str(cp.relative_to(ROOT))]=sha(cp)
    data['sources']=sources;coefficients={}
    for name in NAMES:
        A,B,_=prepare_projection(name,data['manifest'],data['matrices'],data['phases'],data['weights'][name].shape,'modest_timed')
        coefficients[name+'_A']=A;coefficients[name+'_B']=B
    eligible=[]
    for condition in original['conditions']:
        rows=[r for r in model['rows'] if r['name']==condition['option']]
        if condition['passes_all_projections'] and len(rows)==3 and all(r['matches_int4'] for r in rows):eligible.append(condition['option'])
    options=['primary']+[o for o in eligible if o!='primary'];result=dict(selected_modules=selected,selection=selection,field_changes=fields,
        scope='Two selected modules use grid12; all other 52 retain grid8. Original shared carrier, gains, ADC range and phase settings stay frozen.',
        conditions=[],model_controls=[],source_sha256=sources,hardware_measurements=0)
    limit=next(r['ppl'] for r in model['rows'] if r['name']=='INT4')
    for option in options:
        modules=modules_for(data,factory,coefficients,option);rows=[]
        baseline=next(c for c in original['conditions'] if c['option']==option)
        for name in NAMES:
            x=data['x'][name];target=x@data['weights'][name].T;den=np.linalg.norm(x@data['reference'][name].T-target);values=[]
            for repeat in range(4):
                reset({name:modules[name]},732000+repeat*1000000)
                with torch.no_grad():pred=modules[name](torch.from_numpy(x).float()).double().numpy()
                values.append(float(np.linalg.norm(pred-target)/den))
            old=next(r for r in baseline['rows'] if r['name']==name);ratio=float(np.median(values))
            rows.append(dict(name=name,grid8_R=old['median_R'],mixed12_R=ratio,repeat_R=values,absolute_R_change=abs(ratio-old['median_R']),same_classification=(ratio<=1)==old['passes']))
            print('P2 FINER',option,name,ratio,flush=True)
        result['conditions'].append(dict(option=option,rows=rows,passes_all_projections=all(r['mixed12_R']<=1 for r in rows)))
        # Pair borderline model controls whether the original decision passed or failed.
        old_model=[r for r in model['rows'] if r['name']==option]
        if len(old_model)==3 and (max(r['grid8_R'] for r in rows)>.95 or abs(limit-max(r['ppl'] for r in old_model))<.01):
            mix=OUT/'resolution_mix';mix.mkdir(exist_ok=True)
            memory_model_study(data,factory,[option],output_dir=mix,coefficients=coefficients,factory_path=factory_path)
            mixed=json.loads((mix/'model_os8.json').read_text());new_rows=[r for r in mixed['rows'] if r['name']==option]
            result['model_controls'].append(dict(option=option,grid8_ppl=[r['ppl'] for r in old_model],mixed12_ppl=[r['ppl'] for r in new_rows],
                same_classification=all(r['matches_int4'] for r in old_model)==all(r['matches_int4'] for r in new_rows)))
    if result['model_controls']:
        path=OUT/'resolution_mix/model_os8.json';sources[str(path.relative_to(ROOT))]=sha(path)
    for name,digest in sources.items():assert sha(ROOT/name)==digest
    result['maximum_projection_R_change']=max(r['absolute_R_change'] for c in result['conditions'] for r in c['rows'])
    result['projection_classification_changes']=sum(not r['same_classification'] for c in result['conditions'] for r in c['rows'])
    result['created_utc']=datetime.now(timezone.utc).isoformat();(OUT/'finer_controls.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('P2 FINER COMPLETE',result['maximum_projection_R_change'],result['projection_classification_changes'],flush=True)


if __name__=='__main__':main()
