"""P2 provenance, field assembly, factory and saved-output validation."""
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.packed_layer import packed_manifest,module_tiles
from owc.packed_runtime import make_factory
from study_packed_layer import load_inputs,ROOT,OUT,NAMES


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--grid',type=int,choices=[4,8],default=8);ap.add_argument('--spot',action='store_true');a=ap.parse_args();torch.set_num_threads(2)
    shapes=json.loads((ROOT/'reports/system_levers/layer_inventory.json').read_text())['shapes'];manifest=packed_manifest(shapes)
    sources={};artifacts={};parts=0;matrices=[];maximum_passivity=0.
    for mid in range(54):
        meta_path=OUT/f'm{mid:02d}_os{a.grid}.json';meta=json.loads(meta_path.read_text());spec=meta['specification']
        assert spec['tiles']==module_tiles(manifest,mid)
        assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]==meta['experiment_key']
        for name,digest in meta['source_sha256'].items():
            if name in sources:assert sources[name]==digest,'mixed P2 wave source versions'
            sources[name]=digest
        cp=ROOT/meta['transfer'];assert sha(cp)==meta['transfer_sha256'];C=np.load(cp)
        assert C.shape==(1024,1024) and np.isfinite(C).all();run=cp.parent
        for p in range(16):
            path=run/f'source{p}.npy';value=np.load(path)
            assert value.shape==(1024,64) and np.array_equal(value,C[:,p*64:(p+1)*64])
            artifacts[str(path.relative_to(ROOT))]=sha(path);parts+=1
        assert meta['maximum_singular_value']<=1.0001;maximum_passivity=max(maximum_passivity,meta['maximum_singular_value'])
        if mid in [0,27,53]:assert np.linalg.svd(C,compute_uv=False)[0]<=1.0001
        artifacts[str(cp.relative_to(ROOT))]=sha(cp);artifacts[str(meta_path.relative_to(ROOT))]=sha(meta_path);matrices.append(C)
    for name,digest in sources.items():assert sha(ROOT/name)==digest,'changed P2 wave input '+name
    data=load_inputs(a.grid);factory_path=OUT/f'factory_os{a.grid}.json';saved=json.loads(factory_path.read_text())
    assert saved['specification']['source_sha256']==data['sources']
    actual=make_factory(data['manifest'],matrices,data['weights'],data['cal'],data['encoder'])
    assert json.loads(json.dumps(actual))==saved['factory'],'training-only factory replay changed'
    result=dict(grid=a.grid,modules_verified=54,source_files_verified=len(sources),source_parts_verified=parts,
                maximum_recorded_transfer_singular_value=maximum_passivity,independent_passivity_checks=3,factory_replay_exact=True,
                primary_prediction_replays=0,maximum_primary_ratio_recompute_difference=0.,field_spots=[],hardware_measurements=0)
    matrix_path=OUT/f'matrix_os{a.grid}.json';matrix=json.loads(matrix_path.read_text());assert matrix['complete']
    for name,digest in matrix['source_sha256'].items():assert sha(ROOT/name)==digest,'changed packed matrix source '+name
    primary=next(r for r in matrix['conditions'] if r['option']=='primary')
    for row in primary['rows']:
        name=row['name'];x=data['x'][name];target=x@data['weights'][name].T;den=np.linalg.norm(x@data['reference'][name].T-target)
        values=[]
        for repeat in range(4):
            path=OUT/f'prediction_os{a.grid}_{name}_repeat{repeat}.npy';prediction=np.load(path).astype(float)
            assert prediction.shape==target.shape and np.isfinite(prediction).all()
            value=float(np.linalg.norm(prediction-target)/den);values.append(value)
            difference=abs(value-row['repeat_R'][repeat]);assert difference<1e-12
            result['maximum_primary_ratio_recompute_difference']=max(result['maximum_primary_ratio_recompute_difference'],difference)
            artifacts[str(path.relative_to(ROOT))]=sha(path);result['primary_prediction_replays']+=1
        assert float(np.median(values))==row['median_R'] and row['passes']==(np.median(values)<=1)
    if a.spot:
        from propagate_packed_layer import setup
        for mid,port in [(5,0),(27,5),(53,15)]:
            module,spec,sheet,_=setup(mid,a.grid)
            actual=module.matrix(input_tiles=[port],chunk=2)[:,port*64:(port+1)*64].cpu().numpy()
            expected=matrices[mid][:,port*64:(port+1)*64]
            difference=float(np.max(abs(actual-expected)));assert difference<1e-7
            result['field_spots'].append(dict(module=mid,source_port=port,maximum_complex_difference=difference))
            del module;torch.cuda.empty_cache()
    result['source_sha256']=dict(sources,**data['sources']);result['artifact_sha256']=artifacts
    result['validator_sha256']=sha(__file__);result['created_utc']=datetime.now(timezone.utc).isoformat()
    (OUT/f'validation_os{a.grid}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','artifact_sha256']}),flush=True)


if __name__=='__main__':main()
