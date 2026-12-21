"""Actual three-layer shared-source factory, routing and21-projection assessment."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.packed_runtime import make_factory,prepare_projection,PackedProjection
from owc.stacked_layer import projection_key
from owc.layer_tiles import NAMES
from stack_s3_common import ROOT,OUT,CONFIG,config,load_data,hashes,sha,write,checked_sources


def machine(grid=8,selected12=None):
    data=load_data();matrices=[];phases=[];wave_sources={};wavelengths=[]
    selected12=set(selected12 or [])
    for mid in range(162):
        os=12 if mid in selected12 else grid;path=OUT/f'b{mid:03d}_os{os}.json';meta=json.loads(path.read_text());cp=ROOT/meta['transfer'];assert sha(cp)==meta['transfer_sha256']
        matrices.append(np.load(cp));phases.append(meta['modeled_carrier_phase_rad']);wavelengths.append(meta['wavelength_m'])
        for name,digest in meta['source_sha256'].items():
            if name in wave_sources:assert wave_sources[name]==digest,'mixed S3 wave source versions'
            wave_sources[name]=digest
        data['sources'].update(hashes([path,cp]))
    checked_sources(wave_sources);data['sources'].update(wave_sources);data['sources'].update(hashes([Path(__file__),ROOT/'owc/packed_runtime.py']))
    assert len(set(wavelengths))==1
    data.update(matrices=matrices,phases=phases,wavelength=wavelengths[0],grid=grid,selected12=sorted(selected12));return data


def scoped(data,layer):
    bank=config()['physical_bank_order'].index(layer);keys=[projection_key(layer,n) for n in NAMES]
    return dict(manifest=[dict(t,module=t['module']-bank*54) for t in data['manifest'] if t['layer']==layer],
                matrices=data['matrices'][bank*54:(bank+1)*54],phases=data['phases'][bank*54:(bank+1)*54],
                weights={k:data['weights'][k] for k in keys},cal={k:data['cal'][k] for k in keys},encoder=data['encoder'])


def factories(data,reference_grid=8):
    path=OUT/f'factory_os{reference_grid}.json';spec=dict(source_sha256=data['sources'],policy='One global carrier and common ADC over2592 training routes; separately labeled per-layer-bank diagnostic')
    if path.exists():
        old=json.loads(path.read_text());assert old['specification']==spec,'S3 factory provenance changed';return old['factories']
    def build(d):return make_factory(d['manifest'],d['matrices'],d['weights'],d['cal'],d['encoder'])
    result=dict(primary=build(data),per_layer={str(l):build(scoped(data,l)) for l in config()['decoder_layers']})
    write(path,dict(specification=spec,factories=result));return result


def coefficients(data,mode='primary',cache=True):
    tag='mix12_'+'_'.join(map(str,data['selected12'])) if data['selected12'] else f'os{data["grid"]}'
    path=OUT/f'transfers_{tag}_{mode}.npz';meta=path.with_suffix('.json')
    if cache and path.exists():
        old=json.loads(meta.read_text());assert old['source_sha256']==data['sources'];assert sha(path)==old['sha256'];return dict(np.load(path))
    arrays={}
    for layer in config()['decoder_layers']:
        d=scoped(data,layer) if mode=='per_layer_banks' else data
        for name in NAMES:
            key=projection_key(layer,name);A,B,_=prepare_projection(key,d['manifest'],d['matrices'],d['phases'],data['weights'][key].shape,'modest_timed')
            arrays[key+'_A']=A;arrays[key+'_B']=B
    if cache:np.savez(path,**arrays);write(meta,dict(source_sha256=data['sources'],sha256=sha(path)))
    return arrays


def modules(data,factories_value,coeffs,mode='primary'):
    result={}
    for layer in config()['decoder_layers']:
        d=scoped(data,layer) if mode=='per_layer_banks' else data
        factory=factories_value['per_layer'][str(layer)] if mode=='per_layer_banks' else factories_value['primary']
        result[layer]={}
        for i,name in enumerate(NAMES):
            key=projection_key(layer,name);shape=data['weights'][key].shape;tiles=[t for t in d['manifest'] if t['name']==key]
            result[layer][name]=PackedProjection(coeffs[key+'_A'],coeffs[key+'_B'],tiles,shape[1],shape[0],data['encoder'],factory,case='modest_timed',adc_bits=10,seed=730000+layer*100000+i*10000)
    return result


def reset(groups,repeat):
    for layer,mods in groups.items():
        for i,name in enumerate(NAMES):mods[name].reset_rng(734000+repeat*1000000+layer*100000+i*10000)


def construction(data,factories_value):
    result={l:{n:np.zeros_like(data['weights'][projection_key(l,n)],dtype=np.float32) for n in NAMES} for l in config()['decoder_layers']}
    gains=factories_value['primary']['construction_gains']
    for t in data['manifest']:
        p=t['port'];C=data['matrices'][t['module']][p*64:(p+1)*64,p*64:(p+1)*64];gain=gains[t['id']] if t['id'] in gains else gains[str(t['id'])]
        result[t['layer']][t['projection']][t['row']:t['row']+64,t['col']:t['col']+64]=gain*C.real
    return result


def matrix_study(data,factories_value,destination=None,only_primary=False):
    path=OUT/f'matrix_os{data["grid"]}.json' if destination is None else Path(destination);start=time.time()
    sources=dict(data['sources']);sources.update(hashes([OUT/'factory_os8.json']))
    result=dict(complete=False,grid=data['grid'],selected12=data['selected12'],source_sha256=sources,conditions=[],hardware_measurements=0)
    if path.exists():
        old=json.loads(path.read_text());assert old['source_sha256']==sources
        if old['complete']:return old
        result['conditions']=old['conditions']
    for mode in (['primary'] if only_primary else ['primary','per_layer_banks']):
        if any(r['mode']==mode for r in result['conditions']):continue
        arrays=coefficients(data,mode);groups=modules(data,factories_value,arrays,mode);rows=[]
        for layer in config()['decoder_layers']:
            for name in NAMES:
                key=projection_key(layer,name);x=data['x'][key];target=x@data['weights'][key].T;den=np.linalg.norm(x@data['reference'][key].T-target);ratios=[];statistics=[]
                module=groups[layer][name];module.collect_stats=True
                for repeat in range(4):
                    reset({layer:groups[layer]},repeat)
                    with torch.no_grad():pred=module(torch.from_numpy(x).float()).double().numpy()
                    ratios.append(float(np.linalg.norm(pred-target)/den));s=module.last_stats
                    statistics.append({k:v for k,v in s.items() if k!='useful_temporal_mode_photons_by_route'})
                    if mode=='primary':np.save(path.with_name(path.stem+f'_{key}_r{repeat}.npy'),pred.astype(np.float32))
                value=float(np.median(ratios));rows.append(dict(layer=layer,name=name,median_R=value,repeat_R=ratios,passes=value<=1,statistics=statistics))
                print('S3 MATRIX',data['grid'],mode,layer,name,value,flush=True)
        result['conditions'].append(dict(mode=mode,rows=rows,passes=all(r['passes'] for r in rows)));result['seconds']=time.time()-start;write(path,result)
    result['complete']=True;write(path,result);return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--grid',type=int,choices=[4,8],default=8);a=ap.parse_args();torch.set_num_threads(2)
    data=machine(a.grid)
    # The physical factory is always reference-grid8, including the coarse audit.
    factory=factories(data) if a.grid==8 else json.loads((OUT/'factory_os8.json').read_text())['factories']
    matrix_study(data,factory)


if __name__=='__main__':main()
