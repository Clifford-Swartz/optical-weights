"""P2 complete-layer common-source/common-ADC assessment and model replay.

The primary candidate stays fixed. Power/receiver alternatives are labeled
controls; choosing one after validation is exploratory, never a new holdout claim.
"""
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
from owc.layer_tiles import NAMES,INPUT_KEYS
from owc.packed_layer import packed_manifest
from owc.packed_runtime import make_factory,prepare_projection,PackedProjection
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers/packed_p2'
CATALOG={
    'ideal_steady':dict(case='ideal_steady',power_multiplier=1.,adc_bits=10,route_adc=False),
    'modest_steady':dict(case='modest_steady',power_multiplier=1.,adc_bits=10,route_adc=False),
    'primary':dict(case='modest_timed',power_multiplier=1.,adc_bits=10,route_adc=False),
    'power3':dict(case='modest_timed',power_multiplier=3.,adc_bits=10,route_adc=False),
    'power10':dict(case='modest_timed',power_multiplier=10.,adc_bits=10,route_adc=False),
    'adc12':dict(case='modest_timed',power_multiplier=1.,adc_bits=12,route_adc=False),
    'route_adc10':dict(case='modest_timed',power_multiplier=1.,adc_bits=10,route_adc=True)}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_inputs(os):
    sources=[Path(__file__),ROOT/'owc/packed_runtime.py',ROOT/'owc/packed_layer.py',ROOT/'owc/source_routing.py',ROOT/'owc/layer_tiles.py',ROOT/'owc/baselines.py',ROOT/'owc/levers.py',ROOT/'configs/packed_layer_p2.json',ROOT/'reports/system_levers/layer_inventory.json']
    shapes=json.loads((ROOT/'reports/system_levers/layer_inventory.json').read_text())['shapes'];manifest=packed_manifest(shapes)
    matrices=[];phases=[];wavelengths=[];module_meta=[]
    for mid in range(54):
        path=OUT/f'm{mid:02d}_os{os}.json'
        if not path.exists():raise ValueError(f'module {mid} grid {os} is not finished')
        meta=json.loads(path.read_text());cp=ROOT/meta['transfer'];assert sha(cp)==meta['transfer_sha256']
        matrices.append(np.load(cp));phases.append(meta['modeled_carrier_phase_rad']);wavelengths.append(meta['wavelength_m']);module_meta.append(meta)
        sources.extend([path,cp])
    assert len(set(wavelengths))==1,'a shared laser must have one wavelength'
    W={};W4={};cal={};validation={};cache={};evalcache={}
    for name in NAMES:
        wp=ROOT/f'data/matrices/smollm2/L15_{name}.pt';tp=ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[name]}_train.pt';vp=ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[name]}_eval.pt'
        sources.extend([wp,tp,vp]);weight=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W[name]=weight.double().numpy();W4[name]=quantize_rtn(weight,4,group_size=128).double().numpy()
        key=INPUT_KEYS[name]
        if key not in cache:cache[key]=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].float().double().numpy()
        if key not in evalcache:evalcache[key]=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048].float().double().numpy()
        cal[name]=cache[key];validation[name]=evalcache[key]
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    hashes={str(path.relative_to(ROOT)):sha(path) for path in set(sources)}
    return dict(manifest=manifest,matrices=matrices,phases=phases,wavelength=wavelengths[0],weights=W,reference=W4,cal=cal,x=validation,encoder=encoder,sources=hashes,module_metadata=module_meta)


def frozen_factory(data,os):
    path=OUT/f'factory_os{os}.json';spec=dict(source_sha256=data['sources'],protocol='P2 common carrier/common ADC, nominal steady training only')
    if path.exists():
        old=json.loads(path.read_text());assert old['specification']==spec,'factory/runtime versions changed';return old['factory']
    factory=make_factory(data['manifest'],data['matrices'],data['weights'],data['cal'],data['encoder'])
    path.write_text(json.dumps(dict(specification=spec,factory=factory),indent=2,allow_nan=False));return factory


def prepared(data,os,case):
    path=OUT/f'transfers_os{os}_{case}.npz';meta=OUT/f'transfers_os{os}_{case}.json'
    if path.exists():
        saved=json.loads(meta.read_text());assert saved['source_sha256']==data['sources']
        assert sha(path)==saved['transfer_sha256'];return np.load(path)
    arrays={}
    for name in NAMES:
        A,B,tiles=prepare_projection(name,data['manifest'],data['matrices'],data['phases'],data['weights'][name].shape,case)
        arrays[name+'_A']=A;arrays[name+'_B']=B
    np.savez(path,**arrays);meta.write_text(json.dumps(dict(source_sha256=data['sources'],transfer_sha256=sha(path)),indent=2));return arrays


def modules_for(data,factory,coeffs,option):
    spec=CATALOG[option];modules={}
    for n,name in enumerate(NAMES):
        shape=data['weights'][name].shape;tiles=[t for t in data['manifest'] if t['name']==name]
        modules[name]=PackedProjection(coeffs[name+'_A'],coeffs[name+'_B'],tiles,shape[1],shape[0],data['encoder'],factory,**spec,seed=730000+n*10000)
    return modules


def reset(modules,seed):
    for i,name in enumerate(NAMES):
        if name in modules:modules[name].reset_rng(seed+i*10000)


def construction_matrices(data,factory):
    result={name:np.zeros_like(W,dtype=np.float32) for name,W in data['weights'].items()}
    for t in data['manifest']:
        p=t['port'];C=data['matrices'][t['module']][p*64:(p+1)*64,p*64:(p+1)*64]
        gains=factory['construction_gains'];gain=gains[t['id']] if t['id'] in gains else gains[str(t['id'])]
        result[t['name']][t['row']:t['row']+64,t['col']:t['col']+64]=C.real*gain
    return result


def matrix_study(data,factory,os,options,replay=False,factory_grid=None):
    start=time.time();construction=construction_matrices(data,factory);result=dict(scope='Full seven-projection packed layer',oversample=os,complete=False,
        source_sha256=data['sources'],hardware_measurements=0,construction=[],conditions=[],factory=dict(alpha=factory['alpha'],common_adc_limit=factory['adc_limit'],
        carrier_photons_per_exposure=factory['carrier_photons_per_exposure'],route_calibration_photons_min=min(factory['route_calibration_photons']),route_calibration_photons_max=max(factory['route_calibration_photons'])),
        clock=dict(reads_per_layer=864,time_per_read_tau=7,guards=7,guard_time_tau=32,serial_static_projection_time_tau=6272,
                   includes_attention_nonlinearities_or_electronic_work=False),
        source_carrier_energy_floor_joule_per_layer=factory['carrier_photons_per_exposure']*6.62607015e-34*299792458/data['wavelength']*6272)
    factory_grid=os if factory_grid is None else factory_grid
    result['factory_reference_grid']=factory_grid
    result['source_sha256']=dict(data['sources']);result['source_sha256'][str((OUT/f'factory_os{factory_grid}.json').relative_to(ROOT))]=sha(OUT/f'factory_os{factory_grid}.json')
    path=OUT/(f'matrix_os{os}.json' if factory_grid==os else f'matrix_os{os}_factory{factory_grid}.json')
    if path.exists():
        old=json.loads(path.read_text())
        for name,digest in old['source_sha256'].items():assert sha(ROOT/name)==digest,'changed packed assessment source '+name
        result['conditions']=old['conditions']
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(result,indent=2,allow_nan=False))
    for name in NAMES:
        x=data['x'][name];target=x@data['weights'][name].T;den=np.linalg.norm(x@data['reference'][name].T-target)
        ratio=float(np.linalg.norm(x@construction[name].T-target)/den)
        result['construction'].append(dict(name=name,R=ratio,passes=ratio<=1));print('P2 CONSTRUCTION',os,name,ratio,flush=True)
    cache={}
    for option in options:
        existing=next((r for r in result['conditions'] if r['option']==option),None)
        if existing is not None and not replay:continue
        case=CATALOG[option]['case']
        if case not in cache:cache[case]=prepared(data,os,case)
        for artifact in [OUT/f'transfers_os{os}_{case}.npz',OUT/f'transfers_os{os}_{case}.json']:
            result['source_sha256'][str(artifact.relative_to(ROOT))]=sha(artifact)
        modules=modules_for(data,factory,cache[case],option);rows=[]
        for name in NAMES:
            x=data['x'][name];inputs=torch.from_numpy(x).float();target=x@data['weights'][name].T;den=float(np.linalg.norm(x@data['reference'][name].T-target))
            ratios=[];statistics=[];tails=[];modules[name].collect_stats=True
            for repeat in range(4):
                reset({name:modules[name]},732000+repeat*1000000)
                with torch.no_grad():prediction=modules[name](inputs).double().numpy()
                ratios.append(float(np.linalg.norm(prediction-target)/den));statistics.append(modules[name].last_stats)
                per_vector=np.linalg.norm(prediction-target,axis=1)/np.maximum(1e-30,np.linalg.norm(target,axis=1))
                tails.append(dict(median=float(np.median(per_vector)),p95=float(np.quantile(per_vector,.95)),maximum=float(np.max(per_vector))))
                if option=='primary':
                    prediction_path=OUT/f'prediction_os{os}_{name}_repeat{repeat}.npy'
                    if factory_grid!=os:prediction_path=OUT/f'prediction_os{os}_factory{factory_grid}_{name}_repeat{repeat}.npy'
                    if prediction_path.exists():assert np.array_equal(np.load(prediction_path),prediction.astype(np.float32)),'primary projection replay changed'
                    else:np.save(prediction_path,prediction.astype(np.float32))
            row=dict(name=name,repeat_R=ratios,median_R=float(np.median(ratios)),passes=bool(np.median(ratios)<=1),statistics=statistics,
                     int4_relative_error=den/float(np.linalg.norm(target)),per_repeat_vector_relative_error=tails)
            rows.append(row);print('P2 MATRIX',os,option,name,'R',row['median_R'],flush=True)
        actual=dict(option=option,settings=CATALOG[option],rows=rows,passes_all_projections=all(r['passes'] for r in rows))
        if existing is None:result['conditions'].append(actual)
        else:assert actual==existing,'packed matrix assessment replay changed'
        save()
    result['complete']=len(result['conditions'])==len(CATALOG);result['primary_passes']=next((c['passes_all_projections'] for c in result['conditions'] if c['option']=='primary'),None);save();return result


def model_study(data,factory,os,options,factory_grid=None):
    from models import extract as ex
    from models.swap import MatrixLinear,swapped,nll_from_ids
    start=time.time();model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test');digest=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        value=tensor.detach().cpu().contiguous();digest.update(name.encode());digest.update(str((tuple(value.shape),value.dtype)).encode());digest.update(value.numpy().tobytes())
    for name in NAMES:
        assert ex.get_linear(model,15,name).bias is None
        assert np.array_equal(ex.get_linear(model,15,name).weight.detach().cpu().float().numpy(),data['weights'][name].astype(np.float32))
    sources=dict(data['sources']);sources.update({str((ROOT/f'models/{n}.py').relative_to(ROOT)):sha(ROOT/f'models/{n}.py') for n in ['extract','swap']})
    factory_grid=os if factory_grid is None else factory_grid
    sources[str((OUT/f'factory_os{factory_grid}.json').relative_to(ROOT))]=sha(OUT/f'factory_os{factory_grid}.json')
    result=dict(oversample=os,scope='One packed optical decoder layer15; other layers digital',source_sha256=sources,rows=[],hardware_measurements=0,
        protocol=dict(original_state_sha256=digest.hexdigest(),token_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),model_revision=getattr(model.config,'_commit_hash',None),
            dataset='WikiText-2 raw test',predicted_tokens=303831,window_count=297,sequence_length=1024,window_batch=8,torch=torch.__version__,numpy=np.__version__,python=platform.python_version()))
    result['factory_reference_grid']=factory_grid
    path=OUT/(f'model_os{os}.json' if factory_grid==os else f'model_os{os}_factory{factory_grid}.json')
    if path.exists():
        old=json.loads(path.read_text());assert old['protocol']==result['protocol'],'model or corpus protocol changed'
        for name,digest in old['source_sha256'].items():assert sha(ROOT/name)==digest,'changed model replay source '+name
        result['rows']=old['rows']
    def evaluate(label,modules=None,repeat=None):
        if any(r['name']==label and r['repeat']==repeat for r in result['rows']):return
        if modules is None:total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        else:
            if label not in ('INT4','construction'):reset(modules,734000+(repeat or 0)*1000000)
            with swapped(model,15,modules):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count);limit=next((r['ppl'] for r in result['rows'] if r['name']=='INT4'),None)
        result['rows'].append(dict(name=label,repeat=repeat,ppl=ppl,predicted_tokens=count,windows=windows,matches_int4=None if limit is None else ppl<=limit))
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(result,indent=2,allow_nan=False));print('P2 MODEL',label,repeat,ppl,flush=True)
    evaluate('Original');evaluate('INT4',{n:MatrixLinear(torch.from_numpy(W).float()) for n,W in data['reference'].items()})
    evaluate('construction',{n:MatrixLinear(torch.from_numpy(W)) for n,W in construction_matrices(data,factory).items()})
    for option in options:
        coeffs=prepared(data,os,CATALOG[option]['case']);modules=modules_for(data,factory,coeffs,option)
        for artifact in [OUT/f'transfers_os{os}_{CATALOG[option]["case"]}.npz',OUT/f'transfers_os{os}_{CATALOG[option]["case"]}.json']:
            sources[str(artifact.relative_to(ROOT))]=sha(artifact)
        for repeat in range(3):evaluate(option,modules,repeat)
        del modules
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--oversample',type=int,choices=[4,8],default=8);ap.add_argument('--options',default=','.join(CATALOG));ap.add_argument('--model',action='store_true');ap.add_argument('--model-options',default='primary');ap.add_argument('--factory-grid',type=int,choices=[4,8]);ap.add_argument('--replay',action='store_true');a=ap.parse_args();torch.set_num_threads(2)
    data=load_inputs(a.oversample);factory=frozen_factory(data,a.oversample)
    if a.factory_grid and a.factory_grid!=a.oversample:
        fixed=json.loads((OUT/f'factory_os{a.factory_grid}.json').read_text())
        for name,digest in fixed['specification']['source_sha256'].items():assert sha(ROOT/name)==digest
        factory=fixed['factory']
    if a.model:model_study(data,factory,a.oversample,a.model_options.split(','),a.factory_grid)
    else:matrix_study(data,factory,a.oversample,a.options.split(','),a.replay,a.factory_grid)


if __name__=='__main__':main()
