"""Full 576x576 projection: tiled I/O oracle and rescaled historical monolith.

The oracle has ideal passive real transfers, not compiled glass. The monolith
reuses historical ideal masks and has not been trained for C1 construction.
These are feasibility controls, not a declaration of an optimized winner.
"""
from __future__ import annotations
import argparse
from dataclasses import replace,asdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.baselines import quantize_rtn
from owc.levers import relative_error
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.projection import TileProjection,resources

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';HISTORY=ROOT/'runs/capacity_smollm_q/24e9d8efd1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['oracle','mono'],required=True);a=ap.parse_args()
    torch.set_num_threads(2);start=time.time();c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';ep=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    w=torch.load(wp,map_location='cpu',weights_only=False)['W'].float().numpy()
    cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
    ev=torch.load(ep,map_location='cpu',weights_only=False)['X'][1024:2048].float()
    target=ev.double().numpy()@w.astype(float).T
    w4=quantize_rtn(torch.from_numpy(w),4,group_size=128).double().numpy();e4=relative_error(ev.double().numpy()@w4.T,target)
    settings=BlockSettings(**c1['readout']);rows=[]
    source=[Path(__file__),ROOT/'owc/projection.py',ROOT/'owc/candidate.py',wp,tp,ep,ROOT/'configs/candidate_c1.json']
    output=dict(evidence='full_projection_feasibility_control',mode=a.mode,matrix='SmolLM2 L15 q_proj 576x576',
                calibration=['train',2304,4352],heldout=['validation',1024,2048],int4_error=e4,
                resources=dict(monolithic=resources(tile=576),tiled64=resources()),rows=rows)
    def save():
        output['seconds']=time.time()-start;output['created_utc']=datetime.now(timezone.utc).isoformat()
        output['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in source}
        (OUT/f'projection_{a.mode}.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    if a.mode=='oracle':
        output['caveat']='Ideal real passive transfers. No phase masks or construction errors; this is an I/O lower-error control only.'
        for tile in [576,64]:
            for device in range(3):
                rng=np.random.default_rng(101000+device)
                physical=576 if tile==576 else 64
                gains=(1+rng.normal(size=physical)*.01)*np.exp(1j*rng.normal(size=physical)*.02)
                blocks=[];boxes=[]
                for r in range(0,576,tile):
                    for c in range(0,576,tile):
                        wt=w[r:r+tile,c:c+tile];C=wt/max(float(np.linalg.norm(wt)),1e-30)
                        enc=gains[c:c+tile] if tile==576 else gains
                        factory=factory_calibration(C,enc,cal[:,c:c+tile],cal[:,c:c+tile]@wt.astype(float).T,settings)
                        blocks.append(FrozenOpticalBlock(C,enc,factory,settings,seed=103000+device*1000+len(blocks)));boxes.append((r,c,tile,tile))
                assembled=TileProjection(blocks,boxes,576,576)
                with torch.no_grad():pred=assembled(ev).double().numpy()
                error=relative_error(pred,target)
                rows.append(dict(tile=tile,device=device,error=error,int4_ratio=error/e4,passes=error<=e4))
                save();print('ORACLE',tile,device,'R',round(error/e4,4),flush=True)
    else:
        output['caveat']='Historical ideal 576x576 masks, enlarged laterally 4x and axially 16x, without new training. Not an optimized robustness comparison.'
        source += [HISTORY/'phases.npy',HISTORY/'config.yaml',ROOT/'owc/system.py',ROOT/'owc/noise.py',ROOT/'owc/propagate.py']
        base=OpticsConfig(**c1['optics']);noise=NoiseConfig(**c1['nominal_construction_noise'])
        mono=replace(base,P=576,oversample=4)
        noise=replace(noise,gap_rel=noise.gap_rel*base.gaps()[0]/mono.gaps()[0])
        run=ROOT/'runs/_projection_feasibility';run.mkdir(parents=True,exist_ok=True)
        phases=np.load(HISTORY/'phases.npy')
        for os in [2,4]:
            system=OpticalSystem(replace(mono,oversample=os),N=576,M=576,device='cuda')
            with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(phases).to('cuda'))
            system.set_quant_beta(1.)
            conditions=[('sharp',NoiseConfig(),0),('edges',NoiseConfig(edge_rounding=noise.edge_rounding,edge_model='cell'),0)]
            conditions += [('construction',noise,d) for d in range(3)]
            for name,profile,d in conditions:
                cached=run/f'mono_os{os}_{name}_{d}.npy';t=time.time()
                if cached.exists():C=np.load(cached)
                else:
                    draw=sample_draw(profile,system,make_generator(105000+d))
                    with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=2).cpu().numpy()
                    np.save(cached,C)
                rng=np.random.default_rng(107000+d);enc=(1+rng.normal(size=576)*.01)*np.exp(1j*rng.normal(size=576)*.02)
                for io in [False,True]:
                    active=settings if io else BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
                    eg=enc if io else np.ones(576)
                    factory=factory_calibration(C,eg,cal,cal@w.astype(float).T,active)
                    block=FrozenOpticalBlock(C,eg,factory,active,seed=109000+d)
                    with torch.no_grad():pred=block(ev).double().numpy()
                    error=relative_error(pred,target);rows.append(dict(oversample=os,condition=name,device=d,io=io,
                                                                      error=error,int4_ratio=error/e4,passes=error<=e4,eta=factory['eta_mode']))
                    save();print('MONO',os,name,d,'IO',io,'R',round(error/e4,4),'seconds',round(time.time()-t,1),flush=True)
            del system
            if torch.cuda.is_available():torch.cuda.empty_cache()
    save();print('FINISHED',a.mode,round(output['seconds'],1),flush=True)


if __name__=='__main__':main()
