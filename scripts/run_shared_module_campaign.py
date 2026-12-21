"""Sequential M1 campaign; independent assembly pairs and numerical controls."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';start=time.time()
jobs=[]
for assembly in range(8):
    for side in [2,4]:
        for os in [4,8]:jobs.append(dict(side=side,assembly=assembly,os=os,pad=2,condition='nominal'))
jobs += [dict(side=4,assembly=0,os=12,pad=2,condition='nominal'),
         dict(side=4,assembly=0,os=4,pad=4,condition='nominal'),
         dict(side=2,assembly=0,os=8,pad=2,condition='drift'),
         dict(side=4,assembly=0,os=8,pad=2,condition='drift'),
         dict(side=4,assembly=0,os=8,pad=2,condition='clear'),
         dict(side=4,assembly=0,os=8,pad=2,condition='isolated',sources='0,1,4,5,10,15')]
status=dict(stage='starting',completed=[],jobs=jobs,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def save():
    status['elapsed_seconds']=time.time()-start;status['updated_utc']=datetime.now(timezone.utc).isoformat()
    (OUT/'module_m1_progress.json').write_text(json.dumps(status,indent=2))


for job in jobs:
    name=f"s{job['side']}_a{job['assembly']}_os{job['os']}_p{job['pad']}_g1_{job['condition']}.json"
    target=OUT/'module_m1'/name;cached=False
    if target.exists():
        data=json.loads(target.read_text())
        cached=data.get('complete',False) or ('sources' in job and set(map(int,job['sources'].split(',')))<=set(data['selected_sources']))
        if cached:
            for source,digest in data['specification']['source_sha256'].items():
                if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError('changed source '+source)
    status['stage']=name;save();print('M1 JOB',name,'cached',cached,flush=True)
    if not cached:
        args=[sys.executable,'-u',str(ROOT/'scripts/study_shared_module.py'),'--side',str(job['side']),'--assembly',str(job['assembly']),
              '--oversample',str(job['os']),'--pad-factor',str(job['pad']),'--condition',job['condition']]
        if 'sources' in job:args += ['--sources',job['sources']]
        try:subprocess.run(args,cwd=ROOT,check=True)
        except subprocess.CalledProcessError as e:
            status['failed_stage']=name;status['return_code']=e.returncode;save();raise
    status['completed'].append(name);save()
status['stage']='complete';save();print('M1 CAMPAIGN COMPLETE',flush=True)
