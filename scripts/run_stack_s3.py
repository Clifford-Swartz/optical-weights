"""Resumable genuine three-layer campaign plus budget and report delivery."""
from datetime import datetime,timezone
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from stack_s3_common import ROOT,OUT,CONFIG,hashes,write,checked_sources


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    files=[CONFIG,ROOT/'owc/stacked_layer.py']+[ROOT/f'scripts/{name}.py' for name in ['stack_s3_common','prepare_stack_s3','compile_stack_s3','propagate_stack_s3','study_stack_s3','model_stack_s3','check_stack_s3','finer_stack_s3','collect_stack_s3','run_stack_s3']]
    protocol=OUT/'protocol.json'
    if protocol.exists():checked_sources(json.loads(protocol.read_text())['source_sha256'])
    else:write(protocol,dict(source_sha256=hashes(files),created_utc=datetime.now(timezone.utc).isoformat(),policy='Declared before compilation and S3 acceptance; separate diagnostic banks and phase offsets never replace primary'))
    start=time.time();progress=dict(stage='starting',actions=[]);path=OUT/'progress.json'
    def update(stage,**kwargs):progress.update(stage=stage,seconds=time.time()-start,updated_utc=datetime.now(timezone.utc).isoformat(),**kwargs);write(path,progress)
    def run(stage,script,*args):
        update(stage);command=[sys.executable,str(ROOT/'scripts'/script),*map(str,args)];timer=time.time();print('S3 START',stage,flush=True);result=subprocess.run(command,cwd=ROOT)
        progress['actions'].append(dict(stage=stage,command=command,returncode=result.returncode,seconds=time.time()-timer))
        if result.returncode:raise RuntimeError(stage+' failed with exit '+str(result.returncode))
    try:
        run('prepare','prepare_stack_s3.py');run('budget','budget_machine_b1.py');run('publish_initial','publish_study_report.py')
        if a.prepare_only:update('prepared');return
        run('compile','compile_stack_s3.py');run('publish_compiled','publish_study_report.py')
        run('coarse_fields','propagate_stack_s3.py','--grid',4);run('publish_coarse','publish_study_report.py')
        run('reference_fields','propagate_stack_s3.py','--grid',8);run('publish_fields','publish_study_report.py')
        run('reference_matrix','study_stack_s3.py','--grid',8);run('frozen_factory_resolution','study_stack_s3.py','--grid',4)
        run('validate','check_stack_s3.py');run('models','model_stack_s3.py');run('publish_models','publish_study_report.py')
        run('selected_finer_controls','finer_stack_s3.py');run('budget_final','budget_machine_b1.py');run('collect','collect_stack_s3.py')
        run('publish_final','publish_study_report.py');summary=json.loads((OUT/'summary.json').read_text())
        checked_sources(json.loads(protocol.read_text())['source_sha256']);update('complete',primary_gate=summary['primary_joint_gate'],qualified_primary_simulation=summary['qualified_primary_simulation'])
        print('S3 CAMPAIGN COMPLETE',summary['qualified_primary_simulation'],flush=True)
    except Exception as error:update('failed',error=repr(error));raise


if __name__=='__main__':main()
