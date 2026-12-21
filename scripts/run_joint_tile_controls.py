"""Run small joint-wave spacing, resolution and window controls sequentially."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

for os,gap,pad in [(4,64,2),(4,0,2),(4,128,2),(8,64,2),(4,64,4)]:
    subprocess.run([sys.executable,'-u',str(ROOT/'scripts/study_joint_tile_array.py'),'--oversample',str(os),
                    '--gap-pixels',str(gap),'--pad-factor',str(pad)],cwd=ROOT,check=True)
