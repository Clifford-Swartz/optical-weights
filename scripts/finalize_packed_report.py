"""Publish the local P2 report after numerical/model evidence is complete.

Uses the existing LAN server only. It never starts a server or changes network
settings. Failures are persisted; a failed study is not marked complete.
"""
from datetime import datetime,timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';P2=OUT/'packed_p2'
NODE='/mnt/c/Users/Black Mamba/nodejs/node-v22.11.0-win-x64/node.exe'
WINROOT='C:\\Users\\Black Mamba\\Desktop\\Projects\\Light\\optical-weights'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--numerical-pid',type=int);a=ap.parse_args()
    progress=dict(stage='waiting',actions=[],source_sha256={str(Path(__file__).relative_to(ROOT)):sha(__file__)})
    path=P2/'finalization_progress.json'
    def update(stage,**extra):
        progress.update(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
        path.write_text(json.dumps(progress,indent=2))
    def run(stage,command):
        update(stage);start=time.time();result=subprocess.run(command,cwd=ROOT)
        progress['actions'].append(dict(stage=stage,command=command,returncode=result.returncode,seconds=time.time()-start))
        if result.returncode:raise RuntimeError(stage+' failed')
    try:
        while True:
            try:assessment=json.loads((P2/'assessment_progress.json').read_text())
            except (FileNotFoundError,json.JSONDecodeError):
                time.sleep(1);continue
            if assessment['stage']=='failed':raise RuntimeError('assessment failed: '+str(assessment.get('failed_stage')))
            try:finer=json.loads((P2/'finer_controls.json').read_text())
            except (FileNotFoundError,json.JSONDecodeError):finer=None
            if assessment['stage']=='complete' and finer is not None:break
            if a.numerical_pid:
                try:os.kill(a.numerical_pid,0)
                except ProcessLookupError:raise RuntimeError('numerical worker exited before evidence was complete')
            update('waiting',fine_modules=sum((P2/f'm{mid:02d}_os8.json').exists() for mid in range(54)),assessment=assessment['stage'])
            time.sleep(15)
        run('collect',[sys.executable,str(ROOT/'scripts/collect_packed_layer.py')])
        run('report',[sys.executable,str(ROOT/'scripts/report_system_levers.py')])
        run('embed',[NODE,WINROOT+'\\viz\\optical-block-src\\build.mjs'])
        run('widget_validation',[NODE,WINROOT+'\\scripts\\check_levers_report.mjs'])
        run('embedding_validation',[sys.executable,str(ROOT/'scripts/check_levers_embedding.py')])
        update('http_delivery')
        url='http://192.168.1.83:8766/?study=packed-p2&v='+str(time.time_ns())+'#evidence'
        with urllib.request.urlopen(url,timeout=30) as response:body=response.read();status=response.status
        assert status==200 and body==(ROOT/'viz/optical-matrix-block.html').read_bytes(),'served report differs from build'
        (OUT/'http-delivery.html').write_bytes(body)
        delivered=dict(status=status,exact=True,sha256=hashlib.sha256(body).hexdigest(),bytes=len(body),checked_utc=datetime.now(timezone.utc).isoformat())
        (OUT/'http_delivery.json').write_text(json.dumps(delivered,indent=2))
        summary=json.loads((P2/'summary.json').read_text());assert summary['complete']
        update('complete',primary_gate=summary['primary_gate'],report_sha256=sha(OUT/'index.html'),parent_sha256=delivered['sha256'])
        print('P2 FINALIZATION COMPLETE',json.dumps(delivered),flush=True)
    except Exception as error:
        update('failed',error=repr(error));raise


if __name__=='__main__':main()
