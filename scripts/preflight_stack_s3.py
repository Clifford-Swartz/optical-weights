"""Small GPU/data preflight before the long S3 compilation starts."""
import hashlib
from pathlib import Path
import torch
from models import extract as ex
from stack_s3_common import ROOT,OUT,hashes,write


def main():
    torch.set_num_threads(2);torch.cuda.reset_peak_memory_stats();model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'train')[:512]
    keys=[(layer,key) for layer in [14,16] for key in ex.ACT_KEYS]
    acts=ex.capture_from_ids(model,ids,keys,8,512,0,batch_size=1)
    for key,x in acts.items():assert x.shape[0]==8 and torch.isfinite(x).all()
    for layer in [14,16]:
        a=ex.get_linear(model,layer,'q_proj').weight;b=ex.get_linear(model,15,'q_proj').weight;assert a.shape==b.shape and not torch.equal(a,b)
    c=model.config;result=dict(captured_keys=len(acts),peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,max_context=c.max_position_embeddings,source_sha256=hashes([Path(__file__),ROOT/'models/extract.py']))
    assert result['peak_gpu_gb']<2
    write(OUT/'preflight.json',result);print('S3 PREFLIGHT',result,flush=True)


if __name__=='__main__':main()
