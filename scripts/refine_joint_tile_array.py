"""Sixteen-sample joint-array refinement with single-column probing for memory.

All four joint transfers are refined. Only source tile 0's alone transfer is
recomputed, which limits the claim about changes caused by neighboring paths.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.tile_array import JointTileArray
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);start=time.time();base=json.loads((OUT/'layer_joint_os8_gap64_pad2.json').read_text())
    cfg=replace(OpticsConfig(**base['specification']['optics']),oversample=16)
    phasefile=next(ROOT/p for p in base['source_sha256'] if p.endswith('all_phases.npy'));phases=np.load(phasefile)[[0,1,9,10]]
    ref=OpticalSystem(cfg,N=64,M=64,device='cuda');draws=[sample_draw(NoiseConfig(edge_rounding=.025,edge_model='cell'),ref,make_generator(201000+i)) for i in range(4)]
    array=JointTileArray(cfg,phases,draws,gap_pixels=64,device='cuda')
    sources=[Path(__file__),ROOT/'owc/tile_array.py',OUT/'layer_joint_os8_gap64_pad2.json',phasefile]
    sources += [ROOT/p for p in base['source_sha256'] if p.startswith('owc/') or p.startswith('configs/')]
    key=hashlib.sha256(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)},sort_keys=True).encode()).hexdigest()[:12]
    run=ROOT/'runs/_joint_tile_refinement'/key;run.mkdir(parents=True,exist_ok=True)
    path=run/'C_joint16.npy'
    if path.exists():C=np.load(path)
    else:C=array.matrix(chunk=1).cpu().numpy();np.save(path,C)
    sources.append(path);path=run/'C_alone0_16.npy'
    if path.exists():alone=np.load(path)
    else:alone=array.matrix(present=[0],input_tiles=[0],chunk=1).cpu().numpy();np.save(path,alone)
    sources.append(path);diagonal=np.zeros_like(C)
    for i in range(4):diagonal[i*64:(i+1)*64,i*64:(i+1)*64]=C[i*64:(i+1)*64,i*64:(i+1)*64]
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';sources.extend([wp,tp])
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W4=quantize_rtn(W,4,group_size=128)
    X=torch.load(tp,map_location='cpu',weights_only=False)['X'];s=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0);rows=[]
    for i,index in enumerate([0,1,9,10]):
        r,c=index//9*64,index%9*64;wt=W[r:r+64,c:c+64].double().numpy();cal=X[2304:4352,c:c+64].double().numpy();x=X[2048:2304,c:c+64].float()
        target=x.double().numpy()@wt.T;e4=relative_error(x.double().numpy()@W4[r:r+64,c:c+64].double().numpy().T,target)
        cm=C[i*64:(i+1)*64,i*64:(i+1)*64];f=factory_calibration(cm,np.ones(64),cal,cal@wt.T,s);b=FrozenOpticalBlock(cm,np.ones(64),f,s)
        with torch.no_grad():ratio=relative_error(b(x).double().numpy(),target)/e4
        rows.append(dict(tile_id=index,joint_array_ratio=ratio))
    coarse_path=ROOT/'runs/_joint_tile_array'/base['experiment_key']/'C_joint.npy';coarse=np.load(coarse_path);sources.append(coarse_path)
    result=dict(evidence='joint_wave_sixteen_sample_refinement',oversample=16,gap_phase_pixels=64,pad_factor=2,probe_chunk=1,
                rows=rows,alone_source_tiles_refined=[0],maximum_transfer_singular_value=float(np.linalg.svd(C,compute_uv=False)[0]),
                off_diagonal_mode_power_over_diagonal_mode_power=float(np.sum(np.abs(C-diagonal)**2)/np.sum(np.abs(diagonal)**2)),
                source0_diagonal_complex_change_fraction=float(np.linalg.norm(C[:64,:64]-alone[:64,:64])/np.linalg.norm(alone[:64,:64])),
                relative_joint_complex_difference_from_grid8=float(np.linalg.norm(C-coarse)/np.linalg.norm(C)),
                seconds=time.time()-start,hardware_measurements=0,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)})
    assert result['maximum_transfer_singular_value']<=1.0001
    (OUT/'layer_joint_os16_gap64_pad2.json').write_text(json.dumps(result,indent=2));print('JOINT REFINEMENT',json.dumps({k:v for k,v in result.items() if k!='source_sha256'}),flush=True)


if __name__=='__main__':main()
