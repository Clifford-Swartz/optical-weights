"""Check the first 64 output rows once their nine optical tiles are compiled.

This is a prespecified partial-output preview, not a full-projection estimate.
Also records a rigorous lower bound on full R from this subset alone.
"""
from dataclasses import replace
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
    torch.set_num_threads(2);study=json.loads((OUT/'projection_tiled_compiled.json').read_text())
    if study['completed_tiles']<27:raise ValueError('first complete tile group required')
    run=ROOT/'runs/_projection_tiles'/study['experiment_key'];phases=np.load(run/'group0/phases.npy')[:9]
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());cfg=replace(OpticsConfig(**c1['optics']),oversample=4)
    noise=NoiseConfig(**c1['nominal_construction_noise']);settings=BlockSettings(**c1['readout'])
    W=torch.load(ROOT/'data/matrices/smollm2/L15_q_proj.pt',map_location='cpu',weights_only=False)['W'].float()
    cal=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_train.pt',map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
    x=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_eval.pt',map_location='cpu',weights_only=False)['X'][1024:2048].float()
    full_target=x.double().numpy()@W.double().numpy().T;target=full_target[:,:64]
    W4=quantize_rtn(W,4,group_size=128).double().numpy();reference_error=x.double().numpy()@W4.T-full_target
    subset_e4=float(np.linalg.norm(reference_error[:,:64])/np.linalg.norm(target))
    rng=np.random.default_rng(114000);enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    system=OpticalSystem(cfg,N=64,M=64,device='cuda');common=sample_draw(noise,system,make_generator(116000))
    blocks=[];boxes=[]
    for i,c in enumerate(range(0,576,64)):
        with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(phases[i]).to('cuda'))
        draw=sample_draw(noise,system,make_generator(116000+i));draw=replace(draw,level_offsets=common.level_offsets,wavelength=common.wavelength)
        with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
        wt=W[:64,c:c+64].double().numpy();ct=cal[:,c:c+64]
        factory=factory_calibration(C,enc,ct,ct@wt.T,settings)
        blocks.append(FrozenOpticalBlock(C,enc,factory,settings,seed=118000+i));boxes.append((0,c,64,64))
    projection=TileProjection(blocks,boxes,576,64)
    with torch.no_grad():pred=projection(x).double().numpy()
    e=relative_error(pred,target)
    result=dict(scope='First 64 output rows of the 576x576 projection; nine compiled optical tiles',
                subset_ratio=e/subset_e4,full_R_lower_bound=float(np.linalg.norm(pred-target)/np.linalg.norm(reference_error)),
                completed_tiles=study['completed_tiles'],subset_passes=e<=subset_e4,
                note='Subset success is not a full-projection pass; the lower bound cannot establish success.',hardware_measurements=0)
    (OUT/'projection_stripe_preview.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
