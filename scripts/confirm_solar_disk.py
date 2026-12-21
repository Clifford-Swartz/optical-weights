"""Confirm the full apparent solar disk with a 2 nm band using reference projection.

Run after python -m owc.source_covariance. Same frozen scalar optical model,
cached input set, and ideal reference relay. Does not estimate photon SNR.
"""
import json
import math
from pathlib import Path
import numpy as np
import torch

from owc.source_acceptance import score,mix_cross_responses
from owc.source_covariance import projected_cross_response
from owc.transfer import load_run

out=Path("reports/source_acceptance")
screen=json.loads((out/"sweep.json").read_text())
result=json.loads((out/"confirmation.json").read_text())
torch.set_num_threads(2)
h=load_run(screen["run_dir"],device="cuda",with_matrix=False)
allx=torch.load("data/acts/smollm2/L15_attn_in_eval.pt",map_location="cpu",weights_only=False)["X"]
idx=torch.randperm(len(allx),generator=torch.Generator().manual_seed(screen["seed"]))[:screen["samples"]]
X=allx[idx]
W=torch.load("data/matrices/smollm2/L15_q_proj.pt",map_location="cpu",weights_only=False)["W"].double()
T=(X.double()@W.T).numpy()
n=screen["n_calibration"]
central=X.double().numpy()@np.load(Path(screen["run_dir"])/"C_opt.npy").astype(np.complex128).T
gain=float(np.sum(central[:n].real*T[:n])/np.sum(central[:n].real**2))
energy=float(X[n:].double().square().sum())
nodes,weights=np.polynomial.legendre.leggauss(5)
responses=[]
fractions=[]
for offset in nodes:
    response,fraction=projected_cross_response(h.system,X,h.cfg.optics.wavelength+offset*1e-9,4.65e-3)
    responses.append(response)
    fractions.append(fraction)
    print("Full solar disk wavelength offset",offset,"nm",flush=True)
r=dict(bandwidth_nm=2.0,radius_mrad=4.65,spectral_nodes=5,
       reference_power_fraction=float(np.average(fractions,weights=weights)),
       result=score(mix_cross_responses(responses,weights),T,energy,gain,n))
result["full_solar_disk_joint"]=r
(out/"confirmation.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(r,indent=2),flush=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
bands=result["spectral_refinement"]
axes[0].bar([str(int(x["bandwidth_nm"]))+" nm" for x in bands],[100*x["refined"]["error"] for x in bands],color=["#218c74","#c44536"])
threshold=screen["int4_rtn_validation_error"]*100
axes[0].axhline(threshold,color="black",linestyle=":",label="INT4-RTN target")
axes[0].set(ylabel="Held-out activation error (%)",title="Spectral band\nMatched reference paths")
axes[0].legend()
cases=[result["joint_source"][-1],r]
axes[1].bar(["2 nm + narrow cone","2 nm + full solar disk"],[100*x["result"]["error"] for x in cases],color=["#227093","#706fd3"])
axes[1].axhline(threshold,color="black",linestyle=":",label="INT4-RTN target")
axes[1].set(ylabel="Held-out activation error (%)",title="Combined source\nFiltered reference arm")
axes[1].legend(framealpha=1);axes[1].set_ylim(0,11)
fig.suptitle("Mean calculation accuracy - excludes photon/detector/fabrication noise",fontsize=11)
fig.tight_layout();fig.savefig(out/"confirmed_acceptance.png",dpi=170);plt.close(fig)

text=(out/"CONFIRMATION.md").read_text().split("\n## Full solar angular disk plus the 2 nm band")[0]
text+="\n## Full solar angular disk plus the 2 nm band\n\n"
text+=f"Analytic angular covariance plus five spectral quadrature nodes gives error {r['result']['error']:.6f} versus target {screen['int4_rtn_validation_error']:.6f}.\n\n"
text+=f"The projected reference retains {100*r['reference_power_fraction']:.4f}% of reference-arm power. This is not the fraction of all incident solar power converted into useful computation.\n\n"
text+="This passes only a mean-response test under the stated ideal construction. Its shot noise, thermal excess noise, detector noise and unreferenced signal background are not evaluated here. Earlier exposure estimates must not be treated as predictions for this construction.\n\n"
text+="![Confirmed acceptance](confirmed_acceptance.png)\n\nReproduce this final check with scripts/wsl python scripts/confirm_solar_disk.py.\n"
(out/"CONFIRMATION.md").write_text(text)
parent=out/"README.md"
text=parent.read_text()
notice="See [CONFIRMATION.md](CONFIRMATION.md) for refined wavelength sampling, physical reference filtering, and joint wavelength/angular tests. The angular curves below are screening models, not universal limits.\n\n"
if notice not in text:
    heading,body=text.split("\n",1)
    parent.write_text(heading+"\n\n"+notice+body.lstrip("\n"))
