"""Run selected higher-resolution controls after the GPU model campaign exits."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers/packed_p2'


def main():
    while True:
        path=OUT/'assessment_progress.json'
        try:stage=json.loads(path.read_text())['stage']
        except (FileNotFoundError,json.JSONDecodeError):stage='waiting'
        if stage=='failed':raise SystemExit('P2 numerical follow-through stops because main assessments failed')
        if stage=='complete':break
        time.sleep(10)
    subprocess.run([sys.executable,str(ROOT/'scripts/check_packed_finer.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
