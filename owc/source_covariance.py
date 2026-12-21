"""Physical single-mode reference projection for an incoherent angular disk.

For source directions a with power weights w(a), illumination e_a(r)=exp(ik a.r)
and a reference projected onto a uniform mode across the source aperture A:
 alpha(a) = mean_A e_a(r)
 mean signal/reference input cross field = x(r)*f(r)
 f(r) = mean_a e_a(r)*conj(alpha(a))
      = mean_{r' in A} J(r-r'),
 J(delta)=2 J1(k*R*|delta|)/(k*R*|delta|).
The reference power fraction is mean_A f. This is a covariance calculation,
not coherent addition of unrelated source fields. Propagation after encoding is
linear, so one propagation of x*f gives the ensemble-mean homodyne response.

We assume achromatic relaying of this filtered reference into the readout modes,
with carrier path matched on axis. Its losses and electronic/photon noise are
not simulated. Broad angular acceptance of the mean is NOT evidence that all
collected solar power becomes useful coherent computing power.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import fftconvolve
from scipy.special import j1

from .source_acceptance import score,cross_response,trapezoid_weights,mix_cross_responses
from .transfer import load_run
from .system import DeviceDraw


def disk_correlation_filter(pixels, width_m, wavelength_m, radius_rad):
    if pixels<2 or width_m<=0 or wavelength_m<=0 or radius_rad<0:
        raise ValueError("invalid aperture/source")
    if radius_rad==0:
        return np.ones((pixels,pixels),dtype=np.float64)
    d=np.arange(-pixels+1,pixels,dtype=np.float64)*(width_m/pixels)
    arg=2*math.pi/wavelength_m*radius_rad*np.hypot(d[:,None],d[None,:])
    kernel=np.ones_like(arg)
    nz=arg!=0
    kernel[nz]=2*j1(arg[nz])/arg[nz]
    return fftconvolve(np.ones((pixels,pixels)),kernel,mode="same")/pixels**2


@torch.no_grad()
def projected_cross_response(system, inputs, wavelength, radius_rad, resolution=1, chunk=8):
    cfg=system.cfg
    f=disk_correlation_filter(cfg.P*resolution,cfg.P*cfg.pitch,wavelength,radius_rad)
    fraction=float(f.mean())
    factor=torch.as_tensor(f,device=system.stack.phases.device,dtype=system.stack.rdtype)[None,None]
    factor=F.interpolate(factor,size=(cfg.plate_samples,cfg.plate_samples),mode="bilinear",align_corners=False)[0,0]
    prep=system.stack.prepare(DeviceDraw(wavelength=wavelength))
    results=[]
    for i in range(0,len(inputs),chunk):
        z=inputs[i:i+chunk].to(device=system.stack.phases.device,dtype=system.stack.rdtype)
        u,box=system.encoder.forward_box(z)
        field=system.stack.apply(u*factor,prep,box)
        results.append(system.detector(field,return_complex=True).cpu().numpy())
    return np.concatenate(results),fraction


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=128)
    parser.add_argument("--output",default="reports/source_acceptance")
    args=parser.parse_args()
    out=Path(args.output)
    initial=json.loads((out/"sweep.json").read_text())
    h=load_run(initial["run_dir"],device="cuda",with_matrix=False)
    allx=torch.load("data/acts/smollm2/L15_attn_in_eval.pt",map_location="cpu",weights_only=False)["X"]
    idx=torch.randperm(len(allx),generator=torch.Generator().manual_seed(initial["seed"]))[:args.samples]
    X=allx[idx]
    W=torch.load("data/matrices/smollm2/L15_q_proj.pt",map_location="cpu",weights_only=False)["W"].double()
    T=(X.double()@W.T).numpy()
    n=args.samples//2
    if args.samples!=initial["samples"]:
        raise ValueError("use the same sample count as the screening run")
    c0=np.load(Path(initial["run_dir"])/"C_opt.npy")
    c=X.double().numpy()@c0.astype(np.complex128).T
    gain=float(np.sum(c[:n].real*T[:n])/np.sum(c[:n].real**2))
    energy=float(X[n:].double().square().sum())
    cache=Path(initial["cache_dir"])
    def cached(offset,sx=0.,sy=0.):
        import hashlib
        key=(float(offset),float(sx),float(sy))
        p=cache/(hashlib.sha256(repr(key).encode()).hexdigest()[:16]+".npz")
        if p.exists():
            with np.load(p) as d:
                return d["fixed"].copy()
        r=cross_response(h.system,X,h.cfg.optics.wavelength+offset*1e-9,sx,sy,chunk=8)
        np.savez_compressed(p,**r)
        return r["fixed"]
    spectral=[]
    # Bisect the existing trapezoid intervals for 2 nm and 4 nm bands.
    for half in (1.,2.):
        old=next(r for r in initial["spectral_bands"] if r["bandwidth_nm"]==2*half)
        nodes=sorted(set(old["nodes_nm"]+[(a+b)/2 for a,b in zip(old["nodes_nm"][:-1],old["nodes_nm"][1:])]))
        refined=mix_cross_responses([cached(t) for t in nodes],trapezoid_weights(nodes))
        rec=dict(bandwidth_nm=2*half,coarse_error=old["fixed"]["error"],
                 refined=score(refined,T,energy,gain,n),nodes_nm=nodes)
        spectral.append(rec)
        print("spectral",rec,flush=True)

    angular=[]
    for radius in [0.,0.03,0.1,0.3,1.,4.65]:
        cross,frac=projected_cross_response(h.system,X,h.cfg.optics.wavelength,radius*1e-3)
        rec=dict(radius_mrad=radius,reference_power_fraction=frac,
                 result=score(cross,T,energy,gain,n))
        angular.append(rec)
        print("projected reference",rec,flush=True)
    # Grid convergence of the covariance integral at the full solar disk.
    fine,frac=projected_cross_response(h.system,X,h.cfg.optics.wavelength,4.65e-3,resolution=2)
    convergence=dict(radius_mrad=4.65,reference_power_fraction=frac,result=score(fine,T,energy,gain,n))
    # One joint source, 2 nm full band, 0.1 mrad disk; spectral Gauss-Legendre.
    joint=[]
    for count in (3,5):
        nodes,weights=np.polynomial.legendre.leggauss(count)
        cross=[]
        fractions=[]
        for offset in nodes:
            response,frac=projected_cross_response(h.system,X,h.cfg.optics.wavelength+offset*1e-9,0.1e-3)
            cross.append(response)
            fractions.append(frac)
        rec=dict(spectral_nodes=count,bandwidth_nm=2.,radius_mrad=0.1,
                 reference_power_fraction=float(np.average(fractions,weights=weights)),
                 result=score(mix_cross_responses(cross,weights),T,energy,gain,n))
        joint.append(rec)
        print("joint source",rec,flush=True)

    result=dict(spectral_refinement=spectral,projected_reference_angular=angular,
                covariance_grid_convergence=convergence,joint_source=joint,
                validation_error_target=initial["int4_rtn_validation_error"],
                model="Uniform square-aperture reference-mode projection; analytic uniform-disk mutual coherence",
                limitations=["Scalar nondispersive frozen plates; no detector/photon/fabrication noise.",
                             "Reference fraction is the fraction of reference-arm light surviving projection, not total-system optical efficiency.",
                             "Accepting extra angles can preserve mean accuracy while adding unreferenced signal/background noise.",
                             "A real reference relay, solar radiometry and a noise model must be specified before revising exposure times."])
    (out/"confirmation.json").write_text(json.dumps(result,indent=2)+"\n")
    lines=["# Source acceptance: confirmed bands and physical reference filtering","",
           f"Validation target: {result['validation_error_target']:.6f}. 64 calibration and 64 held-out input vectors.",
           "The spectral and angular screening is in README.md. Its fixed reference has idealized angle-independent coupling.",
           "Here the reference is explicitly projected onto a uniform spatial mode over the input square aperture.",
           "The ensemble-mean signal/reference correlation is propagated using the analytical mutual coherence of an angular disk.",
           "", "## Spectral quadrature check (on axis)","",
           "| Full band | Coarse error | Refined error |","|---|---:|---:|"]
    for r in spectral:
        lines.append(f"| {r['bandwidth_nm']:g} nm | {r['coarse_error']:.6f} | {r['refined']['error']:.6f} |")
    lines+=["","## Angular disk with a physical reference-mode projection","",
            "| Half-angle | Mean calculation error | Reference power retained |","|---|---:|---:|"]
    for r in angular:
        lines.append(f"| {r['radius_mrad']:g} mrad | {r['result']['error']:.6f} | {r['reference_power_fraction']:.6g} |")
    lines+=["",f"Double-resolution covariance at 4.65 mrad: error {convergence['result']['error']:.6f}, reference fraction {convergence['reference_power_fraction']:.6g}.",
            "", "## Joint 2 nm spectral band and 0.1 mrad angular disk","",
            "| Spectral quadrature nodes | Mean calculation error | Reference power retained |","|---|---:|---:|"]
    for r in joint:
        lines.append(f"| {r['spectral_nodes']} | {r['result']['error']:.6f} | {r['reference_power_fraction']:.6g} |")
    lines+=["","## Interpretation","",
            "Accuracy is only half the acceptance question. Broader light is useful only if its improved photon rate outweighs reduced interference signal and additional noise.",
            "A reference spatial filter can allow a broader incident angular distribution without giving every incoming mode an equally strong reference.",
            "These results do not establish faster sunlight inference. Recompute noise and radiometry for the explicit reference construction.",
            ""]
    lines+=["- "+s for s in result["limitations"]]
    lines+=["","Code: owc/source_covariance.py. Reproduce with scripts/wsl python -m owc.source_covariance.",""]
    (out/"CONFIRMATION.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
