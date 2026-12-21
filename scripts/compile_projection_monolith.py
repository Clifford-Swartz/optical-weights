"""Compile the enlarged full projection, using validated fast training quadrature.

Reuses the existing compiler state machine through its internal _CompileRun so
the noise sampler can select narrow-edge quadrature without editing shared core
files. Final scoring always uses the reference cell-average wave solver.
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
from owc.config import OpticsConfig,NoiseConfig,CompileConfig
from owc.compile import _CompileRun
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.edge_fast import FastEdges
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.baselines import quantize_rtn
from owc.levers import relative_error
from owc.projection import resources

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fast_draw(noise,system,generator,scale=1.):
    draw=sample_draw(noise,system,generator,scale=scale)
    if noise.edge_rounding:draw=replace(draw,plate_fn=FastEdges(noise.edge_rounding*scale,system.cfg.oversample))
    return draw


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--benchmark',action='store_true');ap.add_argument('--steps',type=int,default=2000)
    ap.add_argument('--refine',type=int,default=200);ap.add_argument('--draws',type=int,default=4);a=ap.parse_args()
    torch.set_num_threads(2);start=time.time();c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    old=OpticsConfig(**c1['optics']);base=replace(old,P=576,oversample=2)
    noise=NoiseConfig(**c1['nominal_construction_noise']);noise=replace(noise,gap_rel=noise.gap_rel*old.gaps()[0]/base.gaps()[0])
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';ep=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();train=torch.load(tp,map_location='cpu',weights_only=False)['X'].float()
    if a.benchmark:
        result=[]
        for os,B in [(2,16),(4,8)]:
            model=OpticalSystem(replace(base,oversample=os),N=576,M=576,device='cuda')
            optimizer=torch.optim.Adam([model.stack.phases],lr=.01);x=train[:B].to('cuda');target=x@W.to('cuda').T
            durations=[];torch.cuda.reset_peak_memory_stats()
            for i in range(4):
                torch.cuda.synchronize();t=time.time();optimizer.zero_grad(set_to_none=True)
                y=model(x,fast_draw(noise,model,make_generator(120000+i)))
                with torch.no_grad():gain=(y*target).sum()/y.square().sum()
                loss=(gain*y-target).square().sum()/target.square().sum();loss.backward();optimizer.step();torch.cuda.synchronize()
                if i>=1:durations.append(time.time()-t)
            result.append(dict(oversample=os,batch=B,seconds_per_step=float(np.median(durations)),peak_gb=torch.cuda.max_memory_allocated()/2**30))
            print('BENCH MONO',result[-1],flush=True);del model,optimizer,x,target,y,loss;torch.cuda.empty_cache()
        (OUT/'projection_mono_benchmark.json').write_text(json.dumps(result,indent=2));return
    sources=[Path(__file__),ROOT/'owc/edge_fast.py',ROOT/'owc/compile.py',ROOT/'owc/system.py',ROOT/'owc/noise.py',ROOT/'owc/candidate.py',wp,tp,ep,ROOT/'configs/candidate_c1.json']
    spec=dict(steps=a.steps,refine=a.refine,draws=a.draws,training=[0,2048],calibration=[2304,4352],
              evaluation=['validation',1024,2048],optics=asdict(base),noise=asdict(noise),
              training_edge_model='narrow-edge GL8; reference cell quadrature at evaluation',
              source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12];run=ROOT/'runs/_projection_monolith'/key;run.mkdir(parents=True,exist_ok=True)
    result=dict(evidence='new_full_576x576_monolithic_compilation',experiment_key=key,specification=spec,rows=[],resources=resources(tile=576))
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        (OUT/'projection_mono_compiled.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    initial=None
    for os,steps,B,lr in [(2,a.steps,16,.05),(4,a.refine,8,.01)]:
        cfg=replace(base,oversample=os)
        cc=CompileConfig(objective='activation',steps=steps,batch=B,lr=lr,seed=0,noise_train=True,prune=False,
                         anneal_start=.3 if os==2 else 0.,anneal_end=.7 if os==2 else 0.,
                         eval_every=500,eval_samples=256,checkpoint_every=500,probe_chunk=2,refine_oversample=0)
        trainer=_CompileRun(W,cfg,cc,train[:2048],train[2048:2304],'A',None,noise,None,'cuda',run/f'os{os}',
                            lambda s:print('MONO TRAIN',os,s,flush=True),256,'auto','common',128,'equal',.3,init_state=initial)
        trainer.sample_draw=fast_draw;compiled=trainer.run()
        initial={k:v.detach().cpu().clone() for k,v in compiled.system.state_dict().items()}
        result[f'training_os{os}']=compiled.metrics;save();del compiled,trainer;torch.cuda.empty_cache()
    torch.save(initial,run/'state.pt')
    cal=train[2304:4352].double().numpy();ev=torch.load(ep,map_location='cpu',weights_only=False)['X'][1024:2048].float()
    w=W.double().numpy();target=ev.double().numpy()@w.T;w4=quantize_rtn(W,4,group_size=128).double().numpy()
    e4=relative_error(ev.double().numpy()@w4.T,target);result['int4_error']=e4;settings=BlockSettings(**c1['readout'])
    for os in [4,8]:
        system=OpticalSystem(replace(base,oversample=os),N=576,M=576,device='cuda');system.load_state_dict(initial);system.set_quant_beta(1.)
        cases=([('expected_edges',-1)] if os==4 else [])+[('constructed',d) for d in range(a.draws if os==4 else 1)]
        for condition,d in cases:
            cached=run/f'C_os{os}_{condition}_{d}.npy'
            if cached.exists():C=np.load(cached)
            else:
                profile=noise if condition=='constructed' else NoiseConfig(edge_rounding=noise.edge_rounding,edge_model='cell')
                draw=sample_draw(profile,system,make_generator(122000+d))
                with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=2 if os==4 else 1).cpu().numpy()
                np.save(cached,C)
            rng=np.random.default_rng(124000+d);enc=(1+rng.normal(size=576)*.01)*np.exp(1j*rng.normal(size=576)*.02)
            for io in [False,True]:
                active=settings if io else BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
                eg=enc if io else np.ones(576);factory=factory_calibration(C,eg,cal,cal@w.T,active)
                block=FrozenOpticalBlock(C,eg,factory,active,seed=126000+d)
                with torch.no_grad():pred=block(ev).double().numpy()
                error=relative_error(pred,target);result['rows'].append(dict(oversample=os,condition=condition,device=d,io=io,error=error,int4_ratio=error/e4,passes=error<=e4,eta=factory['eta_mode']))
                save();print('FULL MONO',os,d,'IO',io,'R',round(error/e4,4),flush=True)
        del system;torch.cuda.empty_cache()
    save();print('FINISHED MONO',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
