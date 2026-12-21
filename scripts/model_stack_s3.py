"""Matched genuine multi-layer PPL, all subsets and common-phase sensitivity."""
from contextlib import ExitStack
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.layer_tiles import NAMES
from owc.stacked_layer import projection_key,subset_label,all_subset_gate
from stack_s3_common import ROOT,OUT,config,hashes,write,checked_sources
from study_stack_s3 import machine,coefficients,modules,reset,construction


def study(data,destination=None,phase_sweep=True,only_primary=False):
    from models import extract as ex
    from models.swap import MatrixLinear,swapped,nll_from_ids
    p=config();path=OUT/'model_os8.json' if destination is None else Path(destination);factory_path=OUT/'factory_os8.json';factory=json.loads(factory_path.read_text())['factories']
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test');digest=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        value=tensor.detach().cpu().contiguous();digest.update(name.encode());digest.update(str((tuple(value.shape),value.dtype)).encode());digest.update(value.numpy().tobytes())
    assert digest.hexdigest()==data['meta']['original_state_sha256'];assert hashlib.sha256(ids.numpy().tobytes()).hexdigest()==data['meta']['token_ids_sha256']
    for layer in p['decoder_layers']:
        for name in NAMES:assert np.array_equal(ex.get_linear(model,layer,name).weight.detach().cpu().float().numpy(),data['weights'][projection_key(layer,name)].astype(np.float32))
    sources=dict(data['sources']);sources.update(hashes([Path(__file__),ROOT/'models/extract.py',ROOT/'models/swap.py',ROOT/'owc/stacked_layer.py',factory_path]))
    primary_arrays=coefficients(data);extra_arrays=coefficients(data,'per_layer_banks') if not only_primary else None
    tag='mix12_'+'_'.join(map(str,data['selected12'])) if data['selected12'] else f'os{data["grid"]}'
    for mode in (['primary'] if only_primary else ['primary','per_layer_banks']):
        fp=OUT/f'transfers_{tag}_{mode}.npz';sources.update(hashes([fp,fp.with_suffix('.json')]))
    protocol=dict(model_state_sha256=digest.hexdigest(),token_ids_sha256=data['meta']['token_ids_sha256'],predicted_tokens=303831,windows=297,sequence_length=1024,batch=2,torch=torch.__version__,numpy=np.__version__,selected12=data['selected12'],phase_sweep=phase_sweep,only_primary=only_primary)
    result=dict(protocol=protocol,source_sha256=sources,rows=[],complete=False,hardware_measurements=0);start=time.time()
    if path.exists():
        old=json.loads(path.read_text());assert old['protocol']==protocol;assert old['source_sha256']==sources;checked_sources(old['source_sha256'])
        if old['complete']:return old
        result['rows']=old['rows']
    def evaluate(kind,layers,groups=None,repeat=None,offset=0.):
        label=subset_label(layers)
        if any(r['kind']==kind and r['subset']==label and r['repeat']==repeat and r['offset']==offset for r in result['rows']):return
        if groups is not None and kind not in ['INT4','construction']:
            reset(groups,repeat or 0)
            for layer in layers:
                for module in groups[layer].values():module.phase=.025+offset
        with ExitStack() as stack:
            if groups is not None:
                for layer in layers:stack.enter_context(swapped(model,layer,groups[layer]))
            total,count,windows=nll_from_ids(model,ids,seq_len=1024,batch_size=2)
        assert count==303831 and windows==297;ppl=math.exp(total/count)
        baseline=next((r['ppl'] for r in result['rows'] if r['kind']=='INT4' and r['subset']==label),None)
        result['rows'].append(dict(kind=kind,subset=label,repeat=repeat,offset=offset,ppl=ppl,predicted_tokens=count,windows=windows,matches_int4=None if baseline is None else ppl<=baseline))
        result['seconds']=time.time()-start;write(path,result);print('S3 MODEL',kind,label,repeat,offset,ppl,flush=True)
    evaluate('Original',[])
    quant={l:{n:MatrixLinear(torch.from_numpy(data['reference'][projection_key(l,n)]).float()) for n in NAMES} for l in p['decoder_layers']}
    for subset in p['assessment']['model_subsets']:evaluate('INT4',subset,quant)
    pure=construction(data,factory);pure={l:{n:MatrixLinear(torch.from_numpy(v)) for n,v in rows.items()} for l,rows in pure.items()};evaluate('construction',p['decoder_layers'],pure);del pure
    primary=modules(data,factory,primary_arrays,'primary')
    for subset in p['assessment']['model_subsets']:
        for repeat in range(3):evaluate('primary',subset,primary,repeat)
    if not only_primary:
        extra=modules(data,factory,extra_arrays,'per_layer_banks')
        for repeat in range(3):evaluate('per_layer_banks',p['decoder_layers'],extra,repeat)
        del extra;torch.cuda.empty_cache()
    if phase_sweep:
        for offset in p['assessment']['common_phase_offsets_rad']:
            for repeat in range(3):evaluate('common_phase_offset',p['decoder_layers'],primary,repeat,offset)
    result['subset_gates']=all_subset_gate(result['rows'],p['assessment']['model_subsets']);result['primary_model_gate']=all(r['passes'] for r in result['subset_gates']);result['complete']=True;write(path,result);return result


def main():
    torch.set_num_threads(2);study(machine(8))


if __name__=='__main__':main()
