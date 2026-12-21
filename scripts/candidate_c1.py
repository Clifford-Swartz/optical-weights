"""Freeze C1, audit fresh inputs/devices, then integrate its one tile into SmolLM2.

The candidate is fixed before fresh activations are captured. No optimization or
operating-point selection is performed on the fresh audit. The model integration
uses ONE 64x64 optical tile in q_proj; its digital complement remains explicit.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem,level_indices
from owc.noise import sample_draw,make_generator
from owc.tolerances import combined_profile
from owc.baselines import quantize_rtn
from owc.levers import relative_error,summarize_draws
from owc.candidate import BlockSettings,factory_calibration,FrozenOpticalBlock,HybridTileLinear

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
BUNDLE=ROOT/'artifacts/candidate-c1';CONFIG=ROOT/'configs/candidate_c1.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))


def prepare():
    if CONFIG.exists():return json.loads(CONFIG.read_text())
    previous=OUT/'construction_confirm_64.json';study=json.loads(previous.read_text());base=study['specification']
    BUNDLE.mkdir(parents=True,exist_ok=True)
    matrix=ROOT/'data/matrices/smollm2/L15_q_proj.pt';train=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';val=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    w=torch.load(matrix,map_location='cpu',weights_only=False)['W'][:64,:64].float().numpy()
    cal=torch.load(train,map_location='cpu',weights_only=False)['X'][2304:2560,:64].float().numpy()
    np.save(BUNDLE/'target_matrix.npy',w);np.save(BUNDLE/'calibration_X.npy',cal)
    optics=dict(base['optics']);optics['oversample']=8
    replicas=[];source=[Path(__file__),ROOT/'owc/candidate.py',ROOT/'owc/noise.py',ROOT/'owc/system.py',ROOT/'owc/config.py',
                       ROOT/'owc/propagate.py',ROOT/'owc/tolerances.py',ROOT/'owc/levers.py',ROOT/'models/extract.py',previous,matrix,train,val]
    for seed in [0,1,2]:
        checkpoint=ROOT/'runs/_construction_confirm'/study['experiment_key']/f'robust_s{seed}/refine/ckpt.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)['system']
        levels=level_indices(state['stack.phases'],16).numpy().astype(np.uint8)
        mask=BUNDLE/f'phase_levels_seed{seed}.npy';np.save(mask,levels);source += [checkpoint,mask]
        replicas.append(dict(compile_seed=seed,phase_mask=str(mask.relative_to(ROOT)),checkpoint=str(checkpoint.relative_to(ROOT))))
    source += [BUNDLE/'target_matrix.npy',BUNDLE/'calibration_X.npy']
    config=dict(id='C1',version=1,role='64-channel optical matrix block simulation',
                primary_compile_seed=0,replicas=replicas,optics=optics,
                nominal_construction_noise=asdict(combined_profile(NoiseConfig(**base['noise']),.5)),
                off_spec_construction_noise=asdict(combined_profile(NoiseConfig(**base['noise']),1.)),
                encoder=dict(kind='coherent signed field',normalization='per-vector absmax, physical field rescales',
                             amplitude_sigma=.01,phase_sigma_rad=.02),readout=asdict(BlockSettings()),
                calibration=dict(vectors=['train',2304,2560],gain='one scalar per assembled device',
                                 adc_range='fixed 8x calibration RMS',policy='frozen before audit inputs'),
                audit=dict(fresh_vectors=4096,exclude_previous_validation_positions=2048,
                           validation_sample_seed=1,sequence_length=512,devices_per_compile=32,dynamic_repeats=4,
                           device_seed_start=81000,encoder_seed_start=83000,runtime_seed_start=85000,
                           acceptance='median and descriptive p95 R <= 1 for every compile seed at the nominal operating point',
                           negative_controls=['100 detected photons/output','0.10 rad reference jitter','full construction errors']),
                integration=dict(model='SmolLM2-135M',layer=15,projection='q_proj',tile=[0,0,64,64],
                                 optical_weight_fraction=64**2/576**2,rest='original digital complement'),
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source},
                assumptions=['Scalar thin-plate optics; thickness and polarization excluded.',
                             'Coherent signed-field encoder and physical normalization assumed.',
                             'No hardware bandwidth, settling, LO saturation or wall-power claim.'])
    write(CONFIG,config);write(BUNDLE/'candidate.json',config)
    return config


def check_sources(config):
    for name,digest in config['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('frozen source changed: '+name)


def fresh_inputs(config):
    path=ROOT/'data/candidates/c1_fresh_validation.pt'
    if path.exists():return torch.load(path,map_location='cpu',weights_only=False)
    from models import extract as ex
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'validation')
    protocol=config['audit'];old=protocol['exclude_previous_validation_positions'];count=protocol['fresh_vectors'];seq=protocol['sequence_length']
    positions=ex.sample_positions((ids.numel()//seq)*seq,old+count,protocol['validation_sample_seed'])
    if set(positions[:old].tolist()) & set(positions[old:].tolist()):raise ValueError('position leakage')
    captured=ex.capture_from_ids(model,ids,[(15,'attn_in')],old+count,seq,protocol['validation_sample_seed'])[(15,'attn_in')]
    previous=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_eval.pt',map_location='cpu',weights_only=False)['X']
    prefix_relative=float(torch.linalg.vector_norm(captured[:old]-previous[:old])/torch.linalg.vector_norm(previous[:old]))
    if prefix_relative>1e-4:raise ValueError('activation-capture prefix drift')
    result=dict(X=captured[old:].contiguous(),positions=positions[old:],
                meta=dict(split='WikiText-2 validation',sequence_length=seq,sample_seed=protocol['validation_sample_seed'],
                          excluded_prior_positions=old,prefix_relative_error=prefix_relative,
                          candidate_sha256=sha(CONFIG),token_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                          model_revision=getattr(model.config,'_commit_hash',None)))
    path.parent.mkdir(parents=True,exist_ok=True);torch.save(result,path)
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
    print('CAPTURED',count,'fresh vectors, prefix relative error',prefix_relative,flush=True)
    return result


def audit(config):
    started=time.time();fresh=fresh_inputs(config);x=fresh['X'][:,:64].double().numpy()
    cal=np.load(BUNDLE/'calibration_X.npy').astype(float);w=np.load(BUNDLE/'target_matrix.npy').astype(float)
    target=x@w.T;tc=cal@w.T;w4=quantize_rtn(torch.from_numpy(w).float(),4,group_size=128).double().numpy()
    e4=relative_error(x@w4.T,target);protocol=config['audit'];settings=BlockSettings(**config['readout'])
    key=sha(CONFIG)[:12];run=ROOT/'runs/_candidate_c1'/key;run.mkdir(parents=True,exist_ok=True)
    result=dict(candidate='C1',config_sha256=sha(CONFIG),evidence='frozen_candidate_fresh_position_and_device_audit',
                inputs=fresh['meta'],fresh_vectors=len(x),int4_error=e4,rows=[],
                acceptance=config['audit']['acceptance'],hardware_measurements=0)
    def save():
        result['seconds']=time.time()-started;result['created_utc']=datetime.now(timezone.utc).isoformat()
        write(OUT/'candidate_c1_audit.json',result)
    for replica in config['replicas']:
        seed=replica['compile_seed'];cfg=OpticsConfig(**config['optics'])
        system=OpticalSystem(cfg,N=64,M=64,device='cuda')
        levels=np.load(ROOT/replica['phase_mask'])
        with torch.no_grad():system.stack.phases.copy_(torch.as_tensor(levels,device='cuda')*(2*math.pi/16))
        system.set_quant_beta(1.)
        for condition in ['nominal','construction_stress']:
            profile=NoiseConfig(**config['nominal_construction_noise' if condition=='nominal' else 'off_spec_construction_noise'])
            buckets={k:[] for k in (['nominal','photon_stress','reference_jitter_stress'] if condition=='nominal' else ['construction_stress'])}
            for d in range(protocol['devices_per_compile']):
                cached=run/f'seed{seed}_{condition}_device{d}.npz'
                if cached.exists():c=np.load(cached)['C']
                else:
                    draw=sample_draw(profile,system,make_generator(protocol['device_seed_start']+d))
                    with torch.no_grad():c=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
                    np.savez_compressed(cached,C=c)
                rng=np.random.default_rng(protocol['encoder_seed_start']+seed*1000+d)
                enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
                calibration=factory_calibration(c,enc,cal,tc,settings)
                if condition=='nominal' and seed==0 and d==0:
                    np.savez_compressed(BUNDLE/'assembled_device.npz',C=c,encoder_gain=enc)
                    write(BUNDLE/'factory_calibration.json',calibration)
                for label in buckets:
                    active=replace(settings,photons=100) if label=='photon_stress' else replace(settings,reference_jitter_rad=.1) if label=='reference_jitter_stress' else settings
                    block=FrozenOpticalBlock(c,enc,calibration,active);errors=[]
                    for repeat in range(protocol['dynamic_repeats']):
                        block.reset_rng(protocol['runtime_seed_start']+seed*10000+d*10+repeat)
                        with torch.no_grad():pred=block(torch.from_numpy(x).float()).double().numpy()
                        errors.append(relative_error(pred,target))
                    buckets[label].append(float(np.median(errors)))
            for label,errors in buckets.items():
                row=dict(compile_seed=seed,condition=label,**summarize_draws(errors,e4),device_ratios=[e/e4 for e in errors])
                result['rows'].append(row);save()
                print('AUDIT',seed,label,'median R',round(row['median_ratio'],4),'p95',round(row['p95_ratio'],4),flush=True)
        del system
        if torch.cuda.is_available():torch.cuda.empty_cache()
    nominal=[r for r in result['rows'] if r['condition']=='nominal']
    result['passes_prespecified_gate']=len(nominal)==3 and all(r['median_ratio']<=1 and r['p95_ratio']<=1 for r in nominal)
    result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in [CONFIG,ROOT/'data/candidates/c1_fresh_validation.pt',BUNDLE/'assembled_device.npz',BUNDLE/'factory_calibration.json']}
    save();print('AUDIT GATE',result['passes_prespecified_gate'],flush=True)


def model_integration(config):
    from models import extract as ex
    from models.swap import swapped,nll_from_ids,MatrixLinear
    started=time.time();model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    w=ex.get_linear_weight(model,15,'q_proj');bias=ex.get_linear(model,15,'q_proj').bias
    device=np.load(BUNDLE/'assembled_device.npz');calibration=json.loads((BUNDLE/'factory_calibration.json').read_text())
    block=FrozenOpticalBlock(device['C'],device['encoder_gain'],calibration,BlockSettings(**config['readout']),seed=99000)
    optical=HybridTileLinear(w,block,bias)
    wref=w.clone();wref[:64,:64]=quantize_rtn(w[:64,:64],4,group_size=128)
    result=dict(candidate='C1',evidence='one_optical_tile_language_model_integration',rows=[],
                optical_tile=[0,0,64,64],optical_fraction_of_q_proj=64**2/576**2,
                remaining_weights='Original model; digital complement',
                caveat='This checks one optical tile in one projection, not a fully optical projection or layer.')
    for name,module in [('Original',None),('INT4 same tile',MatrixLinear(wref,bias)),('C1 optical tile',optical)]:
        if module:
            with swapped(model,15,{'q_proj':module}):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        else:total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count);base=result['rows'][0]['ppl'] if result['rows'] else ppl
        result['rows'].append(dict(name=name,ppl=ppl,delta_ppl=ppl-base,predicted_tokens=count,windows=windows))
        result['seconds']=time.time()-started;result['config_sha256']=sha(CONFIG)
        write(OUT/'candidate_c1_model.json',result);print('MODEL',name,'PPL',ppl,'delta',ppl-base,flush=True)
    print('MODEL FINISHED',result['seconds'],flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['prepare','audit','model','all'],default='all');a=ap.parse_args()
    torch.set_num_threads(2);config=prepare();check_sources(config)
    if a.stage=='prepare':print('FROZEN',CONFIG,sha(CONFIG));return
    if a.stage in ('audit','all'):audit(config)
    if a.stage in ('model','all'):model_integration(config)


if __name__=='__main__':main()
