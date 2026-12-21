"""P2 follow-through: wait for fields, assess, replay, and test model quality.

Waits are short and progress is persisted. GPU model evaluation begins only once
the full wave campaign has finished. The registered primary is never relabeled.
"""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers/packed_p2'


def main():
    OUT.mkdir(parents=True,exist_ok=True);begin=time.time();path=OUT/'assessment_progress.json';progress=dict(stage='starting',actions=[])
    def update(stage,**extra):
        progress.update(stage=stage,seconds=time.time()-begin,updated_utc=datetime.now(timezone.utc).isoformat(),**extra);path.write_text(json.dumps(progress,indent=2))
    def run(stage,script,*args):
        update(stage);command=[sys.executable,str(ROOT/'scripts'/script),*map(str,args)];start=time.time()
        print('P2 ASSESSMENT START',stage,flush=True)
        process=subprocess.run(command,cwd=ROOT)
        progress['actions'].append(dict(stage=stage,command=command,returncode=process.returncode,seconds=time.time()-start))
        if process.returncode:
            update('failed',failed_stage=stage);raise SystemExit(process.returncode)
        update(stage+'_complete');print('P2 ASSESSMENT DONE',stage,flush=True)
    def wait_fields(grid):
        update('waiting_grid'+str(grid))
        while True:
            complete=sum((OUT/f'm{i:02d}_os{grid}.json').exists() for i in range(54))
            update('waiting_grid'+str(grid),finished_modules=complete)
            if complete==54:return
            time.sleep(10)
    wait_fields(4)
    run('coarse_matrix','study_packed_layer.py','--oversample',4)
    run('coarse_validation','check_packed_layer.py','--grid',4)
    wait_fields(8)
    while json.loads((OUT/'wave_progress.json').read_text())['stage']!='complete':time.sleep(2)
    run('reference_matrix','study_packed_layer.py','--oversample',8)
    run('primary_runtime_replay','study_packed_layer.py','--oversample',8,'--options','primary','--replay')
    run('fixed_calibration_resolution','study_packed_layer.py','--oversample',4,'--factory-grid',8)
    run('reference_validation','check_packed_layer.py','--grid',8,'--spot')
    run('primary_model','study_packed_layer.py','--oversample',8,'--model','--model-options','primary')
    matrices=json.loads((OUT/'matrix_os8.json').read_text());model=json.loads((OUT/'model_os8.json').read_text())
    primary=next(c for c in matrices['conditions'] if c['option']=='primary');ppl=[r for r in model['rows'] if r['name']=='primary']
    qualified=primary['passes_all_projections'] and len(ppl)==3 and all(r['matches_int4'] for r in ppl)
    if not qualified:
        # Explicit diagnostic alternatives retain their own source/ADC cost and labels.
        for option in ['power3','power10','adc12','route_adc10']:
            candidate=next(c for c in matrices['conditions'] if c['option']==option)
            if candidate['passes_all_projections']:
                run('model_control_'+option,'study_packed_layer.py','--oversample',8,'--model','--model-options',option)
                current=json.loads((OUT/'model_os8.json').read_text());rows=[r for r in current['rows'] if r['name']==option]
                if len(rows)==3 and all(r['matches_int4'] for r in rows):break
    update('complete',primary_qualified=qualified)
    print('P2 ASSESSMENTS COMPLETE; primary qualified',qualified,flush=True)


if __name__=='__main__':main()
