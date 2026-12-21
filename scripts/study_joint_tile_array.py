"""Joint-wave 2x2 packing control, with a common-window single-tile baseline."""
from dataclasses import asdict,replace
import argparse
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
    ap=argparse.ArgumentParser();ap.add_argument('--oversample',type=int,default=4);ap.add_argument('--gap-pixels',type=int,default=64)
    ap.add_argument('--pad-factor',type=int,default=2);a=ap.parse_args();torch.set_num_threads(2);start=time.time()
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());cfg=replace(OpticsConfig(**c1['optics']),oversample=a.oversample,pad_factor=a.pad_factor)
    old=json.loads((OUT/'projection_tiled_compiled.json').read_text());phasefile=ROOT/f"runs/_projection_tiles/{old['experiment_key']}/all_phases.npy"
    tile_ids=[0,1,9,10];phases=np.load(phasefile)[tile_ids]
    ref=OpticalSystem(cfg,N=64,M=64,device='cuda');edge_only=NoiseConfig(edge_rounding=.025,edge_model='cell')
    draws=[sample_draw(edge_only,ref,make_generator(201000+i)) for i in range(4)]
    array=JointTileArray(cfg,phases,draws,gap_pixels=a.gap_pixels,device='cuda')
    sources=[Path(__file__),ROOT/'owc/tile_array.py',ROOT/'owc/config.py',ROOT/'owc/system.py',ROOT/'owc/propagate.py',
             ROOT/'owc/encode.py',ROOT/'owc/detect.py',ROOT/'owc/noise.py',ROOT/'owc/candidate.py',ROOT/'owc/baselines.py',ROOT/'owc/levers.py',phasefile,
             ROOT/'configs/candidate_c1.json',OUT/'projection_tiled_compiled.json']
    spec=dict(oversample=a.oversample,gap_phase_pixels=a.gap_pixels,pad_factor=a.pad_factor,tile_ids=tile_ids,
              edge_sigma_phase_pixels=.025,other_construction_errors=False,shared_free_space_planes=True,optics=asdict(cfg),
              source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12];run=ROOT/'runs/_joint_tile_array'/key;run.mkdir(parents=True,exist_ok=True)
    joint_path=run/'C_joint.npy'
    if joint_path.exists():joint=np.load(joint_path)
    else:
        joint=array.matrix(chunk=4).cpu().numpy();np.save(joint_path,joint)
    sources.append(joint_path);alone=[]
    for i in range(4):
        path=run/f'C_alone{i}.npy'
        if path.exists():C=np.load(path)
        else:C=array.matrix(present=[i],input_tiles=[i],chunk=4).cpu().numpy();np.save(path,C)
        alone.append(C[i*64:(i+1)*64,i*64:(i+1)*64]);sources.append(path)
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';sources.extend([wp,tp])
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W4=quantize_rtn(W,4,group_size=128)
    X=torch.load(tp,map_location='cpu',weights_only=False)['X'].float();clean=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
    result=dict(evidence='joint_wave_2x2_array_training_tune_control',specification=spec,experiment_key=key,
                physical_gap_mm=a.gap_pixels*cfg.pitch*1000,tile_centre_pitch_mm=(cfg.P+a.gap_pixels)*cfg.pitch*1000,
                optical_gaps_mm=[g*1000 for g in cfg.gaps()],rows=[],hardware_measurements=0,
                caveats=['Only four existing q_proj masks; not a full decoder or model test.',
                         'No inter-plane baffles; opaque gaps exist only in the four mask planes.',
                         'Local edge-cell profiles are retained; touching-region boundary etch physics is not solved.',
                         'No random fabrication, alignment or detector errors in this isolation control.',
                         'Leakage power uses equally energized orthonormal input modes; it is not a parallel-broadcast model error.',
                         'Serial scores accept only the active tile receiver; parallel operation requires all off-diagonal blocks.'])
    diagonal=np.zeros_like(joint)
    for i,index in enumerate(tile_ids):
        diagonal[i*64:(i+1)*64,i*64:(i+1)*64]=joint[i*64:(i+1)*64,i*64:(i+1)*64]
        r,c=(index//9)*64,(index%9)*64;wt=W[r:r+64,c:c+64].double().numpy();w4=W4[r:r+64,c:c+64].double().numpy()
        cal=X[2304:4352,c:c+64].double().numpy();x=X[2048:2304,c:c+64];target=x.double().numpy()@wt.T
        e4=relative_error(x.double().numpy()@w4.T,target);row=dict(tile_id=index,int4_error=e4)
        for label,C in [('alone_same_window',alone[i]),('joint_array',diagonal[i*64:(i+1)*64,i*64:(i+1)*64])]:
            f=factory_calibration(C,np.ones(64),cal,cal@wt.T,clean);block=FrozenOpticalBlock(C,np.ones(64),f,clean)
            with torch.no_grad():row[label+'_ratio']=relative_error(block(x).double().numpy(),target)/e4
        row['diagonal_complex_change_fraction']=float(np.linalg.norm(diagonal[i*64:(i+1)*64,i*64:(i+1)*64]-alone[i])/np.linalg.norm(alone[i]))
        result['rows'].append(row)
    result['off_diagonal_mode_power_over_diagonal_mode_power']=float(np.sum(np.abs(joint-diagonal)**2)/np.sum(np.abs(diagonal)**2))
    result['maximum_transfer_singular_value']=float(np.linalg.svd(joint,compute_uv=False)[0]);assert result['maximum_transfer_singular_value']<=1.0001
    result['seconds']=time.time()-start
    result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)}
    path=OUT/f'layer_joint_os{a.oversample}_gap{a.gap_pixels}_pad{a.pad_factor}.json';path.write_text(json.dumps(result,indent=2,allow_nan=False))
    print('JOINT ARRAY',json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','specification']}),flush=True)


if __name__=='__main__':main()
