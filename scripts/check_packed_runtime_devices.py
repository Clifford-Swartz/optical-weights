"""Check CPU/GPU packed-runtime parity on exact signed source codes."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from study_packed_layer import ROOT,OUT,NAMES,load_inputs,prepared,modules_for


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2);data=load_inputs(4);path=OUT/'factory_os4.json';factory=json.loads(path.read_text())['factory']
    coefficients=prepared(data,4,'modest_timed');modules=modules_for(data,factory,coefficients,'primary');rng=np.random.default_rng(750000);rows=[]
    for name in NAMES:
        module=modules[name];module.noise_enabled=False;module.adc_bits=0
        # Every 64-channel chunk has absmax127, so the test is away from quantizer decision ties.
        x=rng.integers(-127,128,size=(32,module.n_in)).astype(np.float32)
        for col in range(module.cols):x[:,col*64]=127
        tensor=torch.from_numpy(x/32)
        with torch.no_grad():expected=module(tensor).numpy()
        module.to('cuda')
        with torch.no_grad():actual=module(tensor.to('cuda')).cpu().numpy()
        relative=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected));maximum=float(np.max(abs(actual-expected)))
        assert relative<1e-5
        rows.append(dict(projection=name,relative_output_difference=relative,maximum_output_difference=maximum));print('P2 DEVICE PARITY',name,relative,flush=True)
        module.to('cpu')
    sources=dict(data['sources']);sources.update({str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),path,OUT/'transfers_os4_modest_timed.npz',OUT/'transfers_os4_modest_timed.json']})
    result=dict(grid=4,scope='Noiseless pre-ADC emulation parity; no optical hardware measurement',rows=rows,maximum_relative_output_difference=max(r['relative_output_difference'] for r in rows),
                source_sha256=sources,created_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'device_parity.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
