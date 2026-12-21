"""First 64 down-projection outputs: all 24 separately read input tiles.

Training-tune inputs only. The prespecified first output stripe cannot establish
whole-projection or decoder-layer accuracy. It checks the accumulation path.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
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
    torch.set_num_threads(2);start=time.time();study=json.loads((OUT/'layer_compiled.json').read_text());run=ROOT/'runs/_decoder_tiles'/study['experiment_key']
    dest=ROOT/'runs/_decoder_down_stripe'/study['experiment_key'];dest.mkdir(parents=True,exist_ok=True)
    wp=ROOT/'data/matrices/smollm2/L15_down_proj.pt';tp=ROOT/'data/acts/smollm2/L15_down_in_train.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();X=torch.load(tp,map_location='cpu',weights_only=False)['X'].float()
    cal=X[2304:4352].double().numpy();x=X[2048:2304];target=x.double().numpy()@W[:64].double().numpy().T
    e4=relative_error(x.double().numpy()@quantize_rtn(W,4,group_size=128)[:64].double().numpy().T,target)
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());cfg=OpticsConfig(**c1['optics']);noise=NoiseConfig(**c1['nominal_construction_noise'])
    system=OpticalSystem(cfg,N=64,M=64,device='cuda');common=sample_draw(noise,system,make_generator(116000))
    sources=[Path(__file__),wp,tp,ROOT/'configs/candidate_c1.json',ROOT/'scripts/compile_decoder_tiles.py',ROOT/'owc/system.py',
             ROOT/'owc/config.py',ROOT/'owc/noise.py',ROOT/'owc/candidate.py',ROOT/'owc/projection.py',ROOT/'owc/baselines.py',ROOT/'owc/levers.py']
    transfers=[]
    for i in range(648,672):
        phase=run/f'phase_tile{i}.npy';path=dest/f'C_os8_tile{i}.npy';sources.append(phase)
        if path.exists():C=np.load(path)
        else:
            with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(np.load(phase)).to('cuda'))
            draw=sample_draw(noise,system,make_generator(116000+i));draw=replace(draw,level_offsets=common.level_offsets,wavelength=common.wavelength)
            with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
            np.save(path,C)
        transfers.append(C);sources.append(path)
    rng=np.random.default_rng(114000);enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    result=dict(evidence='training_tune_first_down_stripe_accumulation_control',output_rows=[0,64],input_columns=[0,1536],
                separate_optical_measurements=24,scalar_detector_results=1536,electronic_additions=64*23,
                input_note='Training-tune positions 2048:2304; not optimization or factory calibration positions',
                complete_projection=False,complete_decoder_layer=False,int4_error=e4,rows=[],hardware_measurements=0)
    clean=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
    for label,s,encoder in [('Construction only',clean,np.ones(64)),('8-bit receiver',BlockSettings(),enc),
                             ('10-bit receiver',replace(BlockSettings(),adc_bits=10,adc_clip_rms=16),enc)]:
        blocks=[];boxes=[]
        for j,C in enumerate(transfers):
            c=j*64;wt=W[:64,c:c+64].double().numpy();ct=cal[:,c:c+64];f=factory_calibration(C,encoder,ct,ct@wt.T,s)
            blocks.append(FrozenOpticalBlock(C,encoder,f,s,seed=182000+6*10000+j));boxes.append((0,c,64,64))
        module=TileProjection(blocks,boxes,1536,64)
        with torch.no_grad():error=relative_error(module(x).double().numpy(),target)
        result['rows'].append(dict(name=label,error=error,int4_ratio=error/e4,passes=error<=e4));print('DOWN STRIPE',label,'R',error/e4,flush=True)
    result['seconds']=time.time()-start;result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)}
    (OUT/'layer_down_stripe_preview.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
