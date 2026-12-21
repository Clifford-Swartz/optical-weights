"""Run the frozen C1 assembly on CPU. Requires NumPy and PyTorch."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from runtime import BlockSettings,FrozenOpticalBlock

base=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--input',default=str(base/'example_input.npy'))
p.add_argument('--output',default=str(base/'output.npy'));p.add_argument('--seed',type=int,default=99000)
a=p.parse_args();torch.set_num_threads(2)
config=json.loads((base/'candidate.json').read_text());device=np.load(base/'assembled_device.npz')
calibration=json.loads((base/'factory_calibration.json').read_text())
block=FrozenOpticalBlock(device['C'],device['encoder_gain'],calibration,BlockSettings(**config['readout']),seed=a.seed)
x=np.load(a.input)
with torch.no_grad():y=block(torch.as_tensor(x,dtype=torch.float32)).numpy()
np.save(a.output,y)
print(json.dumps(dict(candidate='C1',input_shape=list(x.shape),output_shape=list(y.shape),
                      finite=bool(np.isfinite(y).all()),output=str(a.output),
                      scope='CPU simulation of one fixed 64-channel optical assembly; no hardware timing claim.')))
