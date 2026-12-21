"""Reproduce the historical full matrix before interpreting a geometry transfer."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig
from owc.system import OpticalSystem

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/capacity_smollm_q/24e9d8efd1'


def main():
    torch.set_num_threads(2);start=time.time();cfg=OpticsConfig(P=576,K=4,pitch_wl=4,oversample=4,levels=16,d_rel=1)
    system=OpticalSystem(cfg,N=576,M=576,device='cuda')
    with torch.no_grad():
        system.stack.phases.copy_(torch.from_numpy(np.load(RUN/'phases.npy')).to('cuda'))
        C=system.effective_matrix(complex=True,chunk=2).cpu().numpy()
    expected=np.load(RUN/'C_opt.npy');error=float(np.linalg.norm(C-expected)/np.linalg.norm(expected))
    result=dict(original_complex_transfer_relative_error=error,reproduces_original=error<1e-5,seconds=time.time()-start)
    (ROOT/'reports/system_levers/projection_source_control.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    if not result['reproduces_original']:raise ValueError('historical matrix source failed reproduction')


if __name__=='__main__':main()
