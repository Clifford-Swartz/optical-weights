"""S3 frozen inputs, exact replay, passivity and independent wave probes."""
from dataclasses import replace
import json
from pathlib import Path
import gc
import numpy as np
import torch
from owc.packed_runtime import make_factory
from stack_s3_common import ROOT,OUT,config,sha,hashes,write,checked_sources
from study_stack_s3 import machine,scoped,coefficients,modules,reset


def main():
    torch.set_num_threads(2);protocol=json.loads((OUT/'protocol.json').read_text());checked_sources(protocol['source_sha256'])
    if (OUT/'validation.json').exists():
        old=json.loads((OUT/'validation.json').read_text());checked_sources(old['source_sha256']);checked_sources(old['artifact_sha256']);print('S3 VALIDATION CACHED',flush=True);return
    result=dict(module_grid_records=0,source_parts=0,factory_replays=0,prediction_replays=0,wave_spots=[],device_parity=[],hardware_measurements=0)
    artifacts={}
    for grid in [4,8]:
        data=machine(grid);matrix=json.loads((OUT/f'matrix_os{grid}.json').read_text());assert matrix['complete'];checked_sources(matrix['source_sha256'])
        for mid in range(162):
            path=OUT/f'b{mid:03d}_os{grid}.json';meta=json.loads(path.read_text());C=data['matrices'][mid];assert C.shape==(1024,1024) and np.isfinite(C).all()
            assert meta['global_module']==mid and meta['grid']==grid
            expected=sorted([t for t in data['manifest'] if t['module']==mid],key=lambda t:t['port'])
            if 'reused_from' in meta:
                assert mid<54 and meta['specification']['module']==mid
                for old,new in zip(meta['specification']['tiles'],expected):
                    assert old['id']==new['local_id'] and old['name']==new['projection'] and old['port']==new['port']
            else:assert meta['specification']['tiles']==expected
            assert meta['maximum_singular_value']<=1.0001
            if mid in [0,54,108,161]:assert np.linalg.svd(C,compute_uv=False)[0]<=1.0001
            run=(ROOT/meta['transfer']).parent
            for port in range(16):
                part=run/f'source{port}.npy';assert np.array_equal(np.load(part),C[:,port*64:(port+1)*64]);artifacts.update(hashes([part]));result['source_parts']+=1
            artifacts.update(hashes([path,ROOT/meta['transfer']]));result['module_grid_records']+=1
        factory=json.loads((OUT/'factory_os8.json').read_text())['factories']
        if grid==8:
            def replay(d):return json.loads(json.dumps(make_factory(d['manifest'],d['matrices'],d['weights'],d['cal'],d['encoder'])))
            assert replay(data)==factory['primary'];result['factory_replays']+=1
            for layer in config()['decoder_layers']:assert replay(scoped(data,layer))==factory['per_layer'][str(layer)];result['factory_replays']+=1
        groups=modules(data,factory,coefficients(data));primary=next(c for c in matrix['conditions'] if c['mode']=='primary')
        for row in primary['rows']:
            layer,name=row['layer'],row['name'];key=f'L{layer}_{name}';x=data['x'][key];target=x@data['weights'][key].T;den=np.linalg.norm(x@data['reference'][key].T-target)
            values=[]
            for repeat in range(4):
                reset({layer:groups[layer]},repeat)
                with torch.no_grad():actual=groups[layer][name](torch.from_numpy(x).float()).numpy()
                fp=OUT/f'matrix_os{grid}_{key}_r{repeat}.npy';assert np.array_equal(actual,np.load(fp));ratio=float(np.linalg.norm(actual.astype(float)-target)/den)
                assert abs(ratio-row['repeat_R'][repeat])<1e-12;values.append(ratio);artifacts.update(hashes([fp]));result['prediction_replays']+=1
            assert float(np.median(values))==row['median_R']
        if grid==8:
            rng=np.random.default_rng(920000)
            for layer in config()['decoder_layers']:
                for name in ['q_proj','gate_proj','down_proj']:
                    cpu=groups[layer][name];cpu.noise_enabled=False;cpu.adc_bits=0
                    x=rng.integers(-127,128,size=(8,cpu.n_in)).astype(np.float32);x[:,0]=127
                    with torch.no_grad():a=cpu(torch.from_numpy(x)).numpy();cpu.to('cuda');b=cpu(torch.from_numpy(x).cuda()).cpu().numpy();cpu.to('cpu')
                    relative=float(np.linalg.norm(a-b)/np.linalg.norm(a));assert relative<1e-5
                    result['device_parity'].append(dict(layer=layer,name=name,relative_difference=relative))
        del groups,data;gc.collect();torch.cuda.empty_cache()
    from propagate_stack_s3 import setup
    with torch.no_grad():
        for mid,port in [(54,0),(108,7),(161,15)]:
            m,spec,sheet,sources=setup(mid,8);prepared=m.prepare();meta=json.loads((OUT/f'b{mid:03d}_os8.json').read_text());C=np.load(ROOT/meta['transfer']);r,c=m.positions[port];size=m.P*m.os
            for mode in [0,63]:
                x=torch.zeros(1,64,device='cuda');x[0,mode]=1;field,_=m.local.encoder.forward_box(x);u=torch.zeros(1,size,size,dtype=field.dtype,device='cuda');u[:,r:r+m.Ps,c:c+m.Ps]=field
                actual=m.read(m.stack.apply(u,prepared,m.box))[0].cpu().numpy();maximum=float(np.max(abs(actual-C[:,port*64+mode])));assert maximum<1e-7
                result['wave_spots'].append(dict(module=mid,port=port,mode=mode,maximum_difference=maximum))
                del field,u,actual
            del m,prepared;gc.collect();torch.cuda.empty_cache()
    result['source_sha256']=hashes([Path(__file__),OUT/'protocol.json',OUT/'factory_os8.json',OUT/'matrix_os4.json',OUT/'matrix_os8.json']);result['artifact_sha256']=artifacts
    write(OUT/'validation.json',result);print('S3 VALIDATED',result['module_grid_records'],result['prediction_replays'],flush=True)


if __name__=='__main__':main()
