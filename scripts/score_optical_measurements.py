"""Score a future bench capture: scripts/wsl python scripts/score_optical_measurements.py capture.csv."""
import argparse
import json
from owc.measurement import score_csv

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture');p.add_argument('--output');a=p.parse_args()
    result=json.dumps(score_csv(a.capture),indent=2,allow_nan=False)
    if a.output:
        from pathlib import Path
        Path(a.output).write_text(result,encoding='utf-8')
    else:print(result)
