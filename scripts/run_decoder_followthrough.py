"""Continue an identified compilation into the frozen-layer assessment chain."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--key',required=True);a=ap.parse_args();start=time.time()
    result=dict(experiment_key=a.key,stage='waiting_for_compile',completed=[],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save():
        result['elapsed_seconds']=time.time()-start
        (OUT/'layer_pipeline_status.json').write_text(json.dumps(result,indent=2))
    save()
    while True:
        if time.time()-start>4*3600:raise TimeoutError('identified decoder compilation did not finish within four hours')
        try:study=json.loads((OUT/'layer_compiled.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):time.sleep(10);continue
        if study['experiment_key']!=a.key:raise ValueError('different decoder compilation replaced the requested run')
        if study.get('reference_transfers_complete') and study['completed_tiles']==783:break
        result['completed_new_tiles']=study['completed_tiles'];save();time.sleep(10)
    for script,args in [('audit_decoder_layer.py',['--oversample','4']),('audit_decoder_layer.py',['--oversample','8']),
                        ('study_decoder_receiver_variant.py',[]),('check_decoder_study.py',[])]:
        result['stage']=' '.join([script,*args]);save();print('FOLLOWTHROUGH',result['stage'],flush=True)
        try:subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True)
        except subprocess.CalledProcessError as error:
            result['failed_stage']=result['stage'];result['return_code']=error.returncode;save();raise
        result['completed'].append(result['stage']);save()
    result['stage']='complete';save();print('FOLLOWTHROUGH COMPLETE',flush=True)


if __name__=='__main__':main()
