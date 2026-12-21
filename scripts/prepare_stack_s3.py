"""Capture training/validation inputs and actual weights for new S3 layers."""
import hashlib
import json
from pathlib import Path
import torch
from models import extract as ex
from stack_s3_common import ROOT,OUT,CONFIG,config,hashes,write,checked_sources
from owc.layer_tiles import NAMES,INPUT_KEYS


def main():
    torch.set_num_threads(2);p=config();path=OUT/'inputs.json'
    if path.exists():checked_sources(json.loads(path.read_text())['source_sha256']);print('S3 INPUTS CACHED',flush=True);return
    model,tok=ex.load_model(p['model'],device='cuda');digest=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        value=tensor.detach().cpu().contiguous();digest.update(name.encode());digest.update(str((tuple(value.shape),value.dtype)).encode());digest.update(value.numpy().tobytes())
    p2=json.loads((ROOT/'reports/system_levers/packed_p2/model_os8.json').read_text())
    assert digest.hexdigest()==p2['protocol']['original_state_sha256']
    test=ex.wikitext2_ids(tok,'test');assert hashlib.sha256(test.numpy().tobytes()).hexdigest()==p2['protocol']['token_ids_sha256']
    checked_sources(p2['source_sha256'])
    dest=ROOT/'data/stack_s3';dest.mkdir(parents=True,exist_ok=True);weights={};acts={};sources=[Path(__file__),CONFIG,ROOT/'scripts/stack_s3_common.py',ROOT/'models/extract.py',ROOT/'owc/layer_tiles.py',ROOT/'reports/system_levers/packed_p2/model_os8.json']
    shapes={}
    for layer in p['physical_bank_order']:
        weights[str(layer)]={};acts[str(layer)]={k:{} for k in set(INPUT_KEYS.values())}
        for name in NAMES:
            w=ex.get_linear(model,layer,name).weight.detach().cpu().float();assert ex.get_linear(model,layer,name).bias is None
            if name in shapes:assert shapes[name]==list(w.shape),'different layer geometry'
            shapes[name]=list(w.shape)
            wp=ROOT/f'data/matrices/smollm2/L15_{name}.pt' if layer==15 else dest/f'L{layer}_{name}.pt'
            if layer==15:assert torch.equal(torch.load(wp,map_location='cpu',weights_only=False)['W'].float(),w)
            else:torch.save(dict(W=w,layer=layer,name=name,model_state_sha256=digest.hexdigest()),wp)
            weights[str(layer)][name]=str(wp.relative_to(ROOT));sources.append(wp)
    cap=p['capture'];keys=[(layer,key) for layer in p['new_layers'] for key in ex.ACT_KEYS]
    for split,source,n in [('train','train',cap['train_rows']),('eval','validation',cap['eval_rows'])]:
        ids=ex.wikitext2_ids(tok,source);values=ex.capture_from_ids(model,ids,keys,n,cap['sequence_length'],ex.split_seed(cap['seed'],split),batch_size=cap['window_batch'])
        for layer in p['physical_bank_order']:
            for key in ex.ACT_KEYS:
                fp=ROOT/f'data/acts/smollm2/L15_{key}_{split}.pt' if layer==15 else dest/f'L{layer}_{key}_{split}.pt'
                if layer!=15:torch.save(dict(X=values[(layer,key)],meta=dict(layer=layer,key=key,split=split,source_split=source,seed=cap['seed'],n=n,sequence_length=cap['sequence_length'],window_batch=cap['window_batch'])),fp)
                acts[str(layer)][key][split]=str(fp.relative_to(ROOT));sources.append(fp)
        print('S3 CAPTURE',split,n,flush=True)
    c=model.config
    result=dict(shapes=shapes,weights=weights,acts=acts,original_state_sha256=digest.hexdigest(),token_ids_sha256=p2['protocol']['token_ids_sha256'],
                architecture=dict(layers=c.num_hidden_layers,hidden=c.hidden_size,intermediate=c.intermediate_size,attention_heads=c.num_attention_heads,kv_heads=c.num_key_value_heads,max_context=c.max_position_embeddings,vocab=c.vocab_size),
                source_sha256=hashes(sources))
    write(path,result);print('S3 INPUTS COMPLETE',result['architecture'],flush=True)


if __name__=='__main__':main()
