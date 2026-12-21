"""Build, verify and serve through the already-running local report server."""
from datetime import datetime,timezone
import hashlib
from pathlib import Path
import subprocess
import sys
import urllib.request
from stack_s3_common import ROOT,write

NODE='/mnt/c/Users/Black Mamba/nodejs/node-v22.11.0-win-x64/node.exe'
WINROOT='C:\\Users\\Black Mamba\\Desktop\\Projects\\Light\\optical-weights'


def main():
    commands=[[sys.executable,str(ROOT/'scripts/report_system_levers.py')],[NODE,WINROOT+'\\viz\\optical-block-src\\build.mjs'],
              [NODE,WINROOT+'\\scripts\\check_levers_report.mjs'],[sys.executable,str(ROOT/'scripts/check_levers_embedding.py')]]
    for command in commands:subprocess.run(command,cwd=ROOT,check=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://192.168.1.83:8766/?study=stack-s3#evidence',timeout=30) as response:body=response.read();status=response.status
    assert status==200 and body==(ROOT/'viz/optical-matrix-block.html').read_bytes(),'HTTP build mismatch'
    (ROOT/'reports/system_levers/http-delivery.html').write_bytes(body)
    write(ROOT/'reports/system_levers/http_delivery.json',dict(status=status,exact=True,sha256=hashlib.sha256(body).hexdigest(),bytes=len(body),checked_utc=datetime.now(timezone.utc).isoformat()))
    print('REPORT PUBLISHED AND VERIFIED',len(body),flush=True)


if __name__=='__main__':main()
