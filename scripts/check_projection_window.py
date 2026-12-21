"""Wider-window check of the same full-projection assemblies, without retraining."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.projection import TileProjection
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['mono','tiled'],required=True);a=ap.parse_args();torch.set_num_threads(2)
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());settings=BlockSettings(**c1['readout'])
    W=torch.load(ROOT/'data/matrices/smollm2/L15_q_proj.pt',map_location='cpu',weights_only=False)['W'].float()
    cal=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_train.pt',map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
    x=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_eval.pt',map_location='cpu',weights_only=False)['X'][1024:2048].float()
    target=x.double().numpy()@W.double().numpy().T;w4=quantize_rtn(W,4,group_size=128).double().numpy()
    e4=relative_error(x.double().numpy()@w4.T,target);blocks=[];boxes=[]
    if a.kind=='mono':
        study=json.loads((OUT/'projection_mono_compiled.json').read_text());run=ROOT/'runs/_projection_monolith'/study['experiment_key']
        cfg=replace(OpticsConfig(**study['specification']['optics']),oversample=4,pad_factor=4)
        noise=NoiseConfig(**study['specification']['noise']);state=torch.load(run/'state.pt',map_location='cpu',weights_only=False)
        system=OpticalSystem(cfg,N=576,M=576,device='cuda');system.load_state_dict(state)
        cached=run/'C_os4_pad4_0.npy'
        if cached.exists():C=np.load(cached)
        else:
            draw=sample_draw(noise,system,make_generator(122000))
            with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=1).cpu().numpy()
            np.save(cached,C)
        rng=np.random.default_rng(124000);enc=(1+rng.normal(size=576)*.01)*np.exp(1j*rng.normal(size=576)*.02)
        factory=factory_calibration(C,enc,cal,cal@W.double().numpy().T,settings)
        blocks.append(FrozenOpticalBlock(C,enc,factory,settings,seed=126000));boxes.append((0,0,576,576))
    else:
        study=json.loads((OUT/'projection_tiled_compiled.json').read_text());run=ROOT/'runs/_projection_tiles'/study['experiment_key']
        phases=np.load(run/'all_phases.npy');cfg=replace(OpticsConfig(**c1['optics']),oversample=4,pad_factor=4)
        noise=NoiseConfig(**c1['nominal_construction_noise']);system=OpticalSystem(cfg,N=64,M=64,device='cuda')
        common=sample_draw(noise,system,make_generator(116000));rng=np.random.default_rng(114000)
        enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
        for i,(r,c) in enumerate((r,c) for r in range(0,576,64) for c in range(0,576,64)):
            cached=run/f'C_os4_pad4_device0_tile{i}.npy'
            if cached.exists():C=np.load(cached)
            else:
                with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(phases[i]).to('cuda'))
                draw=sample_draw(noise,system,make_generator(116000+i));draw=replace(draw,level_offsets=common.level_offsets,wavelength=common.wavelength)
                with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
                np.save(cached,C)
            wt=W[r:r+64,c:c+64].double().numpy();ct=cal[:,c:c+64]
            factory=factory_calibration(C,enc,ct,ct@wt.T,settings)
            blocks.append(FrozenOpticalBlock(C,enc,factory,settings,seed=118000+i));boxes.append((r,c,64,64))
    projection=TileProjection(blocks,boxes,576,576)
    with torch.no_grad():pred=projection(x).double().numpy()
    e=relative_error(pred,target);result=dict(kind=a.kind,oversample=4,pad_factor=4,device=0,
                                            int4_ratio=e/e4,passes=e<=e4,no_retraining=True,
                                            same_device_seeds=True,hardware_measurements=0)
    (OUT/f'projection_window_{a.kind}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
