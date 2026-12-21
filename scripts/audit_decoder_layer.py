"""Frozen-gain, separate-readout assessment of all seven compiled projections.

No weight complement or learned correction is retained in the runtime. The
same physical encoder repeats across tiles and projections. Test activations
are never used to refit gains, photon normalization, masks or ADC limits.
"""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import numpy as np
import torch
from owc.layer_tiles import NAMES,INPUT_KEYS,tile_manifest,layer_resources
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration,encode
from owc.projection import TileProjection
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(os,settings,sources,calibrations):
    inventory=json.loads((OUT/'layer_inventory.json').read_text());study=json.loads((OUT/'layer_compiled.json').read_text())
    if study['completed_tiles']!=783 or not study.get('reference_transfers_complete'):raise ValueError('all 783 new masks and transfers must finish first')
    old=json.loads((OUT/'projection_tiled_compiled.json').read_text());run=ROOT/'runs/_decoder_tiles'/study['experiment_key']
    oldrun=ROOT/'runs/_projection_tiles'/old['experiment_key'];rng=np.random.default_rng(114000)
    encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    modules={};weights={};power={};ideal={};reference={};cache={}
    noiseless=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
    for name in NAMES:
        wp=ROOT/f'data/matrices/smollm2/L15_{name}.pt';tp=ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[name]}_train.pt'
        sources.extend([wp,tp]);W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();weights[name]=W
        key=INPUT_KEYS[name]
        if key not in cache:cache[key]=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
        X=cache[key];blocks=[];pure=[];boxes=[];joules=[];quadratures=[];signal_max=[];signal_p999=[];clip_fractions=[]
        for t in [t for t in tile_manifest(inventory['shapes']) if t['name']==name]:
            i,r,c=t['id'],t['row'],t['col'];path=oldrun/f'C_os{os}_device0_tile{i}.npy' if name=='q_proj' else run/f'C_os{os}_tile{i}.npy'
            phase=oldrun/'all_phases.npy' if name=='q_proj' else run/f'phase_tile{i}.npy'
            C=np.load(path);sources.extend([path,phase]);wt=W[r:r+64,c:c+64].double().numpy();ct=X[:,c:c+64];target=ct@wt.T
            factory=factory_calibration(C,encoder,ct,target,settings)
            blocks.append(FrozenOpticalBlock(C,encoder,factory,settings,seed=180000+i));boxes.append((r,c,64,64))
            clean=factory_calibration(C,np.ones(64),ct,target,noiseless)
            pure.append(FrozenOpticalBlock(C,np.ones(64),clean,noiseless))
            mode=(encode(torch.as_tensor(ct),settings.input_bits).numpy()*encoder)@C.T
            quadratures.append(float(np.sum(mode.real**2)/np.sum(np.abs(mode)**2)))
            signal_photons=np.abs(mode)**2*factory['photon_alpha']**2
            signal_max.append(float(np.max(signal_photons)));signal_p999.append(float(np.quantile(signal_photons,.999)))
            clip_fractions.append(float(np.mean(np.abs(mode.real)>factory['adc_limit'])))
            joules.append(64*settings.photons*6.62607015e-34*299792458/(940e-9)/factory['eta_mode'])
            calibrations.append(dict(tile_id=i,name=name,row=r,col=c,transfer=str(path.relative_to(ROOT)),transfer_sha256=sha(path),**factory))
        m,n=W.shape;modules[name]=TileProjection(blocks,boxes,n,m);ideal[name]=TileProjection(pure,boxes,n,m)
        power[name]=dict(signal_source_joule_per_calibration_vector_floor=float(sum(joules)),
                         detected_quadrature_fraction=float(np.mean(quadratures)),
                         maximum_calibration_signal_photons_per_mode=max(signal_max),
                         largest_tile_p999_calibration_signal_photons_per_mode=max(signal_p999),
                         maximum_tile_calibration_adc_clip_fraction=max(clip_fractions),
                         reference_jitter_equivalent_differential_path_sigma_nm=940*settings.reference_jitter_rad/(2*np.pi))
        reference[name]=quantize_rtn(W,4,group_size=128)
    sources += [OUT/'layer_compiled.json',OUT/'projection_tiled_compiled.json',OUT/'layer_inventory.json']
    return modules,ideal,weights,reference,power


def reset(modules,seed):
    for name,module in modules.items():
        for i,b in enumerate(module.blocks):b.reset_rng(seed+NAMES.index(name)*10000+i)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--oversample',type=int,default=8,choices=[4,8]);ap.add_argument('--individual',action='store_true')
    a=ap.parse_args();torch.set_num_threads(2);start=time.time();c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    settings=BlockSettings(**c1['readout']);sources=[Path(__file__),ROOT/'owc/layer_tiles.py',ROOT/'owc/candidate.py',ROOT/'owc/projection.py',
        ROOT/'owc/baselines.py',ROOT/'owc/levers.py',ROOT/'models/swap.py',ROOT/'models/extract.py',ROOT/'configs/candidate_c1.json',ROOT/'configs/decoder_layer_l1.json']
    protocol=json.loads((ROOT/'configs/decoder_layer_l1.json').read_text())
    if asdict(settings)!=protocol['primary_receiver']:raise ValueError('primary receiver differs from prespecified layer protocol')
    calibrations=[];modules,ideal,weights,reference,power=build(a.oversample,settings,sources,calibrations)
    result=dict(evidence='complete_compiled_seven_projection_decoder_layer',layer=15,model='SmolLM2-135M',oversample=a.oversample,
                settings=c1['readout'],resources=layer_resources({n:list(w.shape) for n,w in weights.items()}),
                calibration=['training',2304,4352],matrix_validation=['validation',1024,2048],
                digital_weight_complement=False,post_sum_refitting=False,hardware_measurements=0,
                assemblies=1,matrix_rows=[],model_rows=[],power=power,
                caveats=['One decoder layer only; all other layers remain digital.',
                         'One sampled physical assembly and one compiled mask per tile; no production-yield estimate.',
                         'Serial reads with independent reference jitter; shared static encoder, laser and process offsets.',
                         'Coherent signed-field encoding and physical per-vector normalization are assumptions.',
                         'Signal-source energy excludes LO, encoding/routing loss, wall efficiency and electronics.',
                         'No optical switching, clock, wall power, thick-plate or bench validation.'])
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in set(sources)}
        (OUT/f'layer_audit_os{a.oversample}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    calpath=OUT/f'layer_calibration_os{a.oversample}.json';calpath.write_text(json.dumps(dict(encoder_seed=114000,tiles=calibrations),indent=2));sources.append(calpath)
    for name in NAMES:
        ep=ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[name]}_eval.pt';sources.append(ep)
        X=torch.load(ep,map_location='cpu',weights_only=False)['X'][1024:2048].float();target=X.double().numpy()@weights[name].double().numpy().T
        e4=relative_error(X.double().numpy()@reference[name].double().numpy().T,target)
        with torch.no_grad():clean=relative_error(ideal[name](X).double().numpy(),target)
        errors=[]
        for repeat in range(4):
            reset({name:modules[name]},182000+repeat*100000)
            with torch.no_grad():errors.append(relative_error(modules[name](X).double().numpy(),target))
        ratio=float(np.median(errors)/e4)
        result['matrix_rows'].append(dict(name=name,int4_error=e4,construction_only_ratio=clean/e4,
                                          dynamic_repeat_ratios=[e/e4 for e in errors],median_ratio=ratio,passes=ratio<=1))
        save();print('LAYER MATRIX',name,'R',round(ratio,5),'construction',round(clean/e4,5),flush=True)
    if a.oversample==4:return
    from models import extract as ex
    from models.swap import swapped,nll_from_ids,MatrixLinear
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    digest=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        value=tensor.detach().cpu().contiguous()
        digest.update(name.encode());digest.update(str((tuple(value.shape),value.dtype)).encode());digest.update(value.numpy().tobytes())
    result['model_protocol']=dict(model_repo=getattr(model.config,'_name_or_path',None),
                                  model_revision=getattr(model.config,'_commit_hash',None),
                                  original_state_sha256=digest.hexdigest(),
                                  token_ids_sha256=hashlib.sha256(ids.detach().cpu().numpy().tobytes()).hexdigest(),
                                  dataset='WikiText-2 raw',split='test',sequence_length=1024,window_batch=8,
                                  torch_version=torch.__version__,numpy_version=np.__version__,python=platform.python_version(),
                                  device=torch.cuda.get_device_name(0))
    for name in NAMES:
        if ex.get_linear(model,15,name).bias is not None:raise ValueError('bias must be explicitly retained before evaluating this model')
        torch.testing.assert_close(ex.get_linear(model,15,name).weight.detach().cpu().float(),weights[name],rtol=0,atol=0,
                                   msg='cached compilation target differs from loaded decoder weights')
    paths=[('Original',None),('INT4 all seven',{n:MatrixLinear(w) for n,w in reference.items()}),
           ('Compiled glass construction only',ideal),('Compiled glass + input/readout',modules)]
    if a.individual:paths += [(f'Compiled only {n}',{n:modules[n]}) for n in NAMES]
    for label,swaps in paths:
        if swaps:
            reset({n:m for n,m in swaps.items() if hasattr(m,'blocks')},184000)
            with swapped(model,15,swaps):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        else:total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count);baseline=result['model_rows'][0]['ppl'] if result['model_rows'] else ppl
        row=dict(name=label,ppl=ppl,delta_ppl=ppl-baseline,predicted_tokens=count,windows=windows)
        if len(result['model_rows'])>=2:row['matches_layer_int4']=ppl<=result['model_rows'][1]['ppl']
        result['model_rows'].append(row);save();print('LAYER MODEL',label,'PPL',ppl,'delta',ppl-baseline,flush=True)
    print('FINISHED LAYER AUDIT',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
