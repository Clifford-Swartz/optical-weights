"""P2 model quality at batch2, declared before any P2 model acceptance result.

All digital controls and optical candidates use the SAME batch, corpus and model.
This changes emulation memory demand, not optical source/receiver parameters.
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
from study_packed_layer import ROOT,OUT,NAMES,CATALOG,load_inputs,frozen_factory,prepared,modules_for,reset,construction_matrices


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_study(data,factory,options,output_dir=None,coefficients=None,factory_path=None):
    from models import extract as ex
    from models.swap import MatrixLinear,swapped,nll_from_ids
    output_dir=OUT if output_dir is None else Path(output_dir);output_dir.mkdir(exist_ok=True)
    factory_path=OUT/'factory_os8.json' if factory_path is None else Path(factory_path)
    start=time.time();model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test');digest=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        value=tensor.detach().cpu().contiguous();digest.update(name.encode());digest.update(str((tuple(value.shape),value.dtype)).encode());digest.update(value.numpy().tobytes())
    for name in NAMES:
        assert ex.get_linear(model,15,name).bias is None
        assert np.array_equal(ex.get_linear(model,15,name).weight.detach().cpu().float().numpy(),data['weights'][name].astype(np.float32))
    sources=dict(data['sources']);sources.update({str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),factory_path,ROOT/'models/extract.py',ROOT/'models/swap.py']})
    protocol=dict(original_state_sha256=digest.hexdigest(),token_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),model_revision=getattr(model.config,'_commit_hash',None),
        dataset='WikiText-2 raw test',predicted_tokens=303831,window_count=297,sequence_length=1024,window_batch=2,torch=torch.__version__,numpy=np.__version__,python=platform.python_version())
    result=dict(oversample=8,factory_reference_grid=8,scope='One packed optical decoder layer15; all other layers digital',source_sha256=sources,protocol=protocol,rows=[],hardware_measurements=0)
    path=output_dir/'model_os8.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['protocol']==protocol
        for name,d in old['source_sha256'].items():assert sha(ROOT/name)==d,'changed model result input '+name
        result['rows']=old['rows']
    def evaluate(label,modules=None,repeat=None):
        if any(r['name']==label and r['repeat']==repeat for r in result['rows']):return
        if modules is None:total,count,windows=nll_from_ids(model,ids,seq_len=1024,batch_size=2)
        else:
            if label not in ('INT4','construction'):reset(modules,734000+(repeat or 0)*1000000)
            with swapped(model,15,modules):total,count,windows=nll_from_ids(model,ids,seq_len=1024,batch_size=2)
        assert count==303831 and windows==297
        ppl=math.exp(total/count);limit=next((r['ppl'] for r in result['rows'] if r['name']=='INT4'),None)
        result['rows'].append(dict(name=label,repeat=repeat,ppl=ppl,predicted_tokens=count,windows=windows,matches_int4=None if limit is None else ppl<=limit))
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat();path.write_text(json.dumps(result,indent=2,allow_nan=False))
        print('P2 MODEL BATCH2',label,repeat,ppl,flush=True)
    evaluate('Original');evaluate('INT4',{n:MatrixLinear(torch.from_numpy(W).float()) for n,W in data['reference'].items()})
    evaluate('construction',{n:MatrixLinear(torch.from_numpy(W)) for n,W in construction_matrices(data,factory).items()})
    for option in options:
        if coefficients is None:
            coeffs=prepared(data,8,CATALOG[option]['case'])
            for p in [OUT/f'transfers_os8_{CATALOG[option]["case"]}.npz',OUT/f'transfers_os8_{CATALOG[option]["case"]}.json']:sources[str(p.relative_to(ROOT))]=sha(p)
        else:
            assert CATALOG[option]['case']=='modest_timed';coeffs=coefficients
        modules=modules_for(data,factory,coeffs,option)
        for repeat in range(3):evaluate(option,modules,repeat)
        del modules;torch.cuda.empty_cache()
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--oversample',type=int,choices=[8],default=8);ap.add_argument('--model',action='store_true');ap.add_argument('--model-options',default='primary');a=ap.parse_args();torch.set_num_threads(2)
    data=load_inputs(8);factory=frozen_factory(data,8);model_study(data,factory,a.model_options.split(','))


if __name__=='__main__':main()
